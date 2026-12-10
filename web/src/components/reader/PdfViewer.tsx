import {
  forwardRef,
  useCallback,
  useEffect,
  useImperativeHandle,
  useRef,
  useState,
} from 'react';
import * as pdfjsLib from 'pdfjs-dist';
import type { PDFDocumentProxy } from 'pdfjs-dist';
import workerUrl from 'pdfjs-dist/build/pdf.worker.min.mjs?url';
import type { CitationTarget } from '../../store/useAppStore';
import { findPageInDoc, normalisePage } from './pdfSearch';

pdfjsLib.GlobalWorkerOptions.workerSrc = workerUrl;

const PAGE_GAP = 18; // must match .pdf-pages gap
const AHEAD = 2; // pages rendered below the current one
const BEHIND = 1; // pages kept rendered above it
const KEEP_AHEAD = 8; // past this a canvas is released
const KEEP_BEHIND = 4;

interface Entry {
  number: number;
  height: number;
  top: number;
  holder: HTMLDivElement | null;
  host: HTMLDivElement | null;
  canvas: HTMLCanvasElement | null;
  task: { cancel: () => void; promise: Promise<void> } | null;
  rendered: boolean;
  busy: boolean;
}

interface Placeholder {
  number: number;
  height: number;
}

export interface PdfViewerHandle {
  goToPage(page: number): void;
  reload(): void;
}

interface Props {
  paperId: number;
  onPageChange: (current: number, total: number) => void;
  /** A citation click waiting to be turned into a page number. */
  target?: CitationTarget | null;
  onTargetHandled?: () => void;
}

/**
 * Lazy, windowed PDF rendering.
 *
 * A paper is 50-100 pages, so rendering them all up front makes opening one
 * feel broken. Each page is a placeholder of the right height; only the pages
 * around the viewport become canvases, one at a time, and canvases far behind
 * are released again. That keeps a 100-page paper's memory flat.
 */
export const PdfViewer = forwardRef<PdfViewerHandle, Props>(function PdfViewer(
  { paperId, onPageChange, target = null, onTargetHandled },
  ref,
) {
  const containerRef = useRef<HTMLDivElement>(null);
  const docRef = useRef<PDFDocumentProxy | null>(null);
  const entriesRef = useRef<Entry[]>([]);
  const tokenRef = useRef(0);
  const currentRef = useRef(1);
  const totalRef = useRef(0);
  const scaleRef = useRef(1);
  const renderChainRef = useRef<Promise<void>>(Promise.resolve());
  const pendingRestoreRef = useRef<number | null>(null);
  const onPageChangeRef = useRef(onPageChange);
  const onTargetHandledRef = useRef(onTargetHandled);
  // Which paper the currently loaded document belongs to. A citation can
  // arrive in the same click that switches papers, so the jump must wait for
  // the new document instead of searching the old one.
  const docPaperRef = useRef<number | null>(null);
  // The target object currently being searched. Comparing identity (not the
  // nonce) still lets a second badge clicked while the first search runs win.
  const processedTargetRef = useRef<CitationTarget | null>(null);
  // Extracted page text, keyed by page number. Filled by citation lookups so
  // clicking a second badge does not re-extract every page again.
  const pageTextRef = useRef<Map<number, string>>(new Map());

  const [entries, setEntries] = useState<Placeholder[]>([]);
  const [totalPages, setTotalPages] = useState(0);
  const [progress, setProgress] = useState<{ loaded: number; total: number } | null>(
    null,
  );
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    onPageChangeRef.current = onPageChange;
  }, [onPageChange]);

  useEffect(() => {
    onTargetHandledRef.current = onTargetHandled;
  }, [onTargetHandled]);

  const layoutPages = useCallback(() => {
    let top = 0;
    entriesRef.current.forEach((entry) => {
      entry.top = top;
      top += entry.height + PAGE_GAP;
    });
  }, []);

  const pageAtScroll = useCallback((y: number) => {
    let current = 1;
    for (const entry of entriesRef.current) {
      if (entry.top <= y + 2) current = entry.number;
      else break;
    }
    return current;
  }, []);

  const releaseCanvas = useCallback((entry: Entry) => {
    if (!entry.rendered || !entry.canvas) return;
    entry.canvas.width = 0;
    entry.canvas.height = 0;
    entry.canvas.remove();
    entry.canvas = null;
    entry.rendered = false;
    entry.holder?.classList.remove('ready');
  }, []);

  const releaseDoc = useCallback(() => {
    for (const entry of entriesRef.current) {
      if (entry.task) {
        try {
          entry.task.cancel();
        } catch {
          // already finished
        }
      }
      if (entry.canvas) {
        entry.canvas.width = 0;
        entry.canvas.height = 0;
        entry.canvas.remove();
      }
      entry.holder = null;
      entry.host = null;
    }
    entriesRef.current = [];
    renderChainRef.current = Promise.resolve();
    pageTextRef.current = new Map();
    docPaperRef.current = null;
    if (docRef.current) {
      void docRef.current.destroy();
      docRef.current = null;
    }
  }, []);

  const renderPage = useCallback(
    async (entry: Entry) => {
      const token = tokenRef.current;
      const doc = docRef.current;
      const holder = entry.holder;
      const host = entry.host;

      try {
        if (!doc || !holder || !host || entry.rendered) return;
        // Scrolled past while queued: leave the placeholder.
        if (Math.abs(entry.number - currentRef.current) > KEEP_AHEAD) return;

        const page = await doc.getPage(entry.number);
        if (token !== tokenRef.current) return;

        const viewport = page.getViewport({ scale: scaleRef.current });
        const dpr = window.devicePixelRatio || 1;
        const canvas = document.createElement('canvas');
        canvas.width = Math.floor(viewport.width * dpr);
        canvas.height = Math.floor(viewport.height * dpr);
        canvas.style.width = `${viewport.width}px`;
        canvas.style.height = `${viewport.height}px`;
        host.appendChild(canvas);
        entry.canvas = canvas;

        // A page whose real height differs from page 1's estimate (mixed page
        // sizes) re-anchors the offsets so scroll stays truthful.
        if (Math.round(viewport.height) !== entry.height) {
          entry.height = Math.round(viewport.height);
          holder.style.height = `${entry.height}px`;
          layoutPages();
          setEntries((previous) =>
            previous.map((item) =>
              item.number === entry.number
                ? { ...item, height: entry.height }
                : item,
            ),
          );
        }

        const context = canvas.getContext('2d');
        if (!context) return;

        entry.task = page.render({
          canvasContext: context,
          viewport,
          // Identity at dpr=1; upscales the backing store on retina.
          transform: [dpr, 0, 0, dpr, 0, 0] as [
            number,
            number,
            number,
            number,
            number,
            number,
          ],
        });
        await entry.task.promise;
        if (token !== tokenRef.current) return;

        entry.rendered = true;
        holder.classList.add('ready');
      } catch {
        // A cancelled or superseded render is the normal path here.
      } finally {
        entry.busy = false;
        entry.task = null;
      }
    },
    [layoutPages],
  );

  const queueRender = useCallback(
    (entry: Entry) => {
      if (entry.rendered || entry.busy) return;
      entry.busy = true;
      // One render at a time: PDF.js paints on the main thread, and firing a
      // dozen at once is what makes scrolling stutter.
      renderChainRef.current = renderChainRef.current
        .then(() => renderPage(entry))
        .catch(() => {});
    },
    [renderPage],
  );

  const updateWindow = useCallback(() => {
    const container = containerRef.current;
    if (!container || !entriesRef.current.length) return;

    const current = pageAtScroll(container.scrollTop);
    currentRef.current = current;
    onPageChangeRef.current(current, totalRef.current);

    entriesRef.current.forEach((entry) => {
      const distance = entry.number - current;
      if (distance >= -BEHIND && distance <= AHEAD) queueRender(entry);
      else if (distance < -KEEP_BEHIND || distance > KEEP_AHEAD) {
        releaseCanvas(entry);
      }
    });
  }, [pageAtScroll, queueRender, releaseCanvas]);

  const goToPage = useCallback(
    (page: number) => {
      const entry = entriesRef.current[page - 1];
      const container = containerRef.current;
      if (!entry || !container) return;
      container.scrollTop = entry.top;
      updateWindow();
    },
    [updateWindow],
  );

  // -- citation → page --------------------------------------------------- //

  const pageText = useCallback(async (doc: PDFDocumentProxy, number: number) => {
    const cached = pageTextRef.current.get(number);
    if (cached != null) return cached;
    const page = await doc.getPage(number);
    const content = await page.getTextContent();
    const text = normalisePage(
      content.items
        .map((item) => ('str' in item ? item.str : ''))
        .join(' '),
    );
    pageTextRef.current.set(number, text);
    return text;
  }, []);

  const findPage = useCallback(
    async (wanted: CitationTarget): Promise<number | null> => {
      const doc = docRef.current;
      if (!doc || docPaperRef.current !== wanted.paperId) return null;
      return findPageInDoc(
        {
          numPages: doc.numPages,
          text: (number) => pageText(doc, number),
        },
        wanted.section,
        wanted.query ?? '',
        () => docRef.current === doc,
      );
    },
    [pageText],
  );

  useEffect(() => {
    if (!target) {
      // A target is consumed once; forgetting it lets the same citation be
      // clicked again later.
      processedTargetRef.current = null;
      return;
    }
    if (target.paperId !== paperId) return;
    // Switching papers and setting the target happen in one click, so wait
    // until the document actually belongs to the cited paper.
    if (!docRef.current || docPaperRef.current !== paperId) return;
    if (!entriesRef.current.length) return;
    if (processedTargetRef.current === target) return;
    processedTargetRef.current = target;
    let cancelled = false;
    void findPage(target)
      .then((page) => {
        if (cancelled) return;
        if (page != null) goToPage(page);
        onTargetHandledRef.current?.();
      })
      .catch(() => {
        if (!cancelled) onTargetHandledRef.current?.();
      });
    return () => {
      cancelled = true;
    };
  }, [target, paperId, entries, findPage, goToPage]);

  const load = useCallback(
    async (targetPaperId: number, restorePage = 1) => {
      const token = ++tokenRef.current;
      releaseDoc();
      currentRef.current = restorePage;
      pendingRestoreRef.current = restorePage;
      setEntries([]);
      setTotalPages(0);
      totalRef.current = 0;
      setError(null);
      setProgress(null);

      try {
        const task = pdfjsLib.getDocument({
          url: `/api/pdf/${targetPaperId}`,
          // Self-hosted: copied out of pdfjs-dist at build time, so the
          // reader does not depend on a CDN.
          cMapUrl: '/pdfjs/cmaps/',
          cMapPacked: true,
          standardFontDataUrl: '/pdfjs/standard_fonts/',
        });
        task.onProgress = (event: { loaded: number; total: number }) => {
          if (token === tokenRef.current) {
            setProgress({ loaded: event.loaded, total: event.total });
          }
        };

        const doc = await task.promise;
        if (token !== tokenRef.current) {
          void doc.destroy();
          return;
        }
        docRef.current = doc;
        docPaperRef.current = targetPaperId;

        // Page 1 sets the scale; every placeholder is sized from it, corrected
        // per page when a page's real viewport differs.
        const first = await doc.getPage(1);
        if (token !== tokenRef.current) return;

        const base = first.getViewport({ scale: 1 });
        const container = containerRef.current;
        const available = Math.max(320, (container?.clientWidth ?? 800) - 40);
        const scale = Math.min(2, Math.max(0.4, available / base.width));
        const height = Math.round(base.height * scale);
        scaleRef.current = scale;

        const next: Entry[] = [];
        let top = 0;
        for (let number = 1; number <= doc.numPages; number += 1) {
          next.push({
            number,
            height,
            top,
            holder: null,
            host: null,
            canvas: null,
            task: null,
            rendered: false,
            busy: false,
          });
          top += height + PAGE_GAP;
        }

        entriesRef.current = next;
        setEntries(next.map((entry) => ({ number: entry.number, height: entry.height })));
        totalRef.current = doc.numPages;
        setTotalPages(doc.numPages);
        setProgress(null);
        onPageChangeRef.current(restorePage, doc.numPages);
      } catch (loadError) {
        if (token !== tokenRef.current) return;
        setError(
          loadError instanceof Error ? loadError.message : String(loadError),
        );
      }
    },
    [releaseDoc],
  );

  useEffect(() => {
    void load(paperId, 1);
    return () => {
      tokenRef.current += 1;
      releaseDoc();
    };
  }, [paperId, load, releaseDoc]);

  // After the placeholders are committed: restore the page to scroll to, then
  // start rendering the window around it.
  useEffect(() => {
    if (!entries.length) return;
    const restore = pendingRestoreRef.current;
    if (restore != null) {
      pendingRestoreRef.current = null;
      const container = containerRef.current;
      const entry = entriesRef.current[restore - 1];
      if (container && entry) container.scrollTop = entry.top;
    }
    updateWindow();
  }, [entries, updateWindow]);

  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;

    let frame = 0;
    const onScroll = () => {
      if (frame) return;
      frame = requestAnimationFrame(() => {
        frame = 0;
        updateWindow();
      });
    };
    container.addEventListener('scroll', onScroll, { passive: true });
    return () => {
      container.removeEventListener('scroll', onScroll);
      if (frame) cancelAnimationFrame(frame);
    };
  }, [updateWindow]);

  useEffect(() => {
    let timer = 0;
    const onResize = () => {
      window.clearTimeout(timer);
      timer = window.setTimeout(() => {
        // Re-rendering at the new width loses the canvases, so the page the
        // reader was on is restored rather than dropped back to page 1.
        void load(paperId, currentRef.current);
      }, 350);
    };
    window.addEventListener('resize', onResize);
    return () => {
      window.removeEventListener('resize', onResize);
      window.clearTimeout(timer);
    };
  }, [load, paperId]);

  useImperativeHandle(
    ref,
    () => ({
      goToPage,
      reload() {
        void load(paperId, currentRef.current);
      },
    }),
    [goToPage, load, paperId],
  );

  const progressText = progress?.total
    ? `正在加载 PDF… ${Math.round((progress.loaded / progress.total) * 100)}%`
    : '正在加载 PDF…';

  return (
    <div className="pdf-scroll" id="pdf-scroll" ref={containerRef}>
      {error ? (
        <div className="pane-empty">
          <div className="big">PDF 加载失败</div>
          <div className="small">{error}</div>
        </div>
      ) : entries.length === 0 ? (
        <div className="loading-row">
          <span className="spinner" />
          <span id="pdf-progress">{progressText}</span>
        </div>
      ) : (
        <div className="pdf-pages" id="pdf-pages">
          {entries.map((entry) => (
            <div
              key={entry.number}
              className="pdf-page"
              data-page={entry.number}
              style={{ height: entry.height }}
              ref={(node) => {
                const target = entriesRef.current.find(
                  (item) => item.number === entry.number,
                );
                if (target) target.holder = node;
              }}
            >
              <div
                className="pdf-canvas"
                ref={(node) => {
                  const target = entriesRef.current.find(
                    (item) => item.number === entry.number,
                  );
                  if (target) target.host = node;
                }}
              />
              <span className="pdf-num">
                {entry.number} / {totalPages}
              </span>
            </div>
          ))}
        </div>
      )}
    </div>
  );
});
