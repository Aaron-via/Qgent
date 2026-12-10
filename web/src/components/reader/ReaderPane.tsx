import {
  lazy,
  Suspense,
  useEffect,
  useState,
  type CSSProperties,
  type RefObject,
} from 'react';
import { usePapers } from '../../api/queries';
import { useAppStore } from '../../store/useAppStore';
import { PageNav } from './PageNav';
import { PaperPicker } from './PaperPicker';
import type { PdfViewerHandle } from './PdfViewer';

// PDF.js is large and only needed once a paper is opened. Keeping it out of
// the initial bundle is the difference between a fast first paint and a page
// that downloads a PDF engine before showing the library.
const LazyPdfViewer = lazy(() =>
  import('./PdfViewer').then((module) => ({ default: module.PdfViewer })),
);

interface Props {
  style?: CSSProperties;
  viewerRef: RefObject<PdfViewerHandle>;
}

export function ReaderPane({ style, viewerRef }: Props) {
  const activeId = useAppStore((state) => state.activeId);
  const mode = useAppStore((state) => state.mode);
  const citationTarget = useAppStore((state) => state.citationTarget);
  const clearCitationTarget = useAppStore(
    (state) => state.clearCitationTarget,
  );
  const papersQuery = usePapers();
  const papers = papersQuery.data ?? [];
  const [page, setPage] = useState({ current: 1, total: 0 });

  useEffect(() => {
    setPage({ current: 1, total: 0 });
  }, [activeId]);

  const paper = papers.find((item) => item.id === activeId);
  const title =
    activeId == null ? '未选择论文' : (paper?.title ?? `paper_id=${activeId}`);

  return (
    <section className="pane reader" id="reader" style={style}>
      <div className="pane-head">
        <div className="pane-title" id="reader-title">
          {title}
        </div>
        <PaperPicker />
        <PageNav
          current={page.current}
          total={page.total}
          onGo={(number) => viewerRef.current?.goToPage(number)}
        />
      </div>

      {activeId == null ? (
        <div className="pane-empty" id="reader-empty">
          <div className="big">
            {mode === 'multi' ? '多篇全局模式' : '左侧选择一篇论文'}
          </div>
          <div className="small">
            {mode === 'multi'
              ? '提问后，回答里引用的论文会出现在上方下拉框，选中即可在这里阅读原文'
              : '原文 PDF 会在这里分页渲染，支持鼠标滚动阅读'}
          </div>
        </div>
      ) : (
        <Suspense
          fallback={
            <div className="loading-row">
              <span className="spinner" />
              <span>正在加载阅读器…</span>
            </div>
          }
        >
          <LazyPdfViewer
            ref={viewerRef}
            paperId={activeId}
            target={
              citationTarget && citationTarget.paperId === activeId
                ? citationTarget
                : null
            }
            onTargetHandled={clearCitationTarget}
            onPageChange={(current, total) =>
              setPage((previous) =>
                previous.current === current && previous.total === total
                  ? previous
                  : { current, total },
              )
            }
          />
        </Suspense>
      )}
    </section>
  );
}
