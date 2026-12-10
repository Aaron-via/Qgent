import {
  useEffect,
  useRef,
  useState,
  type KeyboardEvent as ReactKeyboardEvent,
  type PointerEvent as ReactPointerEvent,
  type ReactNode,
} from 'react';
import { usePapers, useRepair } from '../../api/queries';
import { useAppStore } from '../../store/useAppStore';
import { useAuth } from '../auth/authContext';
import { PaperList } from './PaperList';
import { TaskList } from './TaskList';
import { UploadDropzone } from './UploadDropzone';
import { UsageDialog } from './UsageDialog';

// The upload block and the library share the sidebar height. The split is a
// fraction (not pixels) so it survives window resizes; null means "auto", the
// content's natural height capped by CSS.
const SPLIT_KEY = 'qgent.upload-split';
const MIN_SPLIT = 0.12;
const MAX_SPLIT = 0.7;
const MIN_UPLOAD_PX = 120;
// Room kept for the library label, the list and the footer.
const LIBRARY_RESERVE_PX = 200;

function clampSplit(value: number): number {
  return Math.min(MAX_SPLIT, Math.max(MIN_SPLIT, value));
}

export function Sidebar() {
  const papersQuery = usePapers();
  const { required: authRequired, user: authUser, logout } = useAuth();
  const [usageOpen, setUsageOpen] = useState(false);
  const activeId = useAppStore((state) => state.activeId);
  const openPaper = useAppStore((state) => state.openPaper);
  const repair = useRepair();
  const asideRef = useRef<HTMLElement>(null);
  const uploadRef = useRef<HTMLDivElement>(null);
  const dragRef = useRef<{
    pointerId: number;
    startY: number;
    startHeight: number;
    total: number;
  } | null>(null);
  const [split, setSplit] = useState<number | null>(() => {
    try {
      const raw = window.localStorage.getItem(SPLIT_KEY);
      const value = raw == null ? Number.NaN : Number(raw);
      return Number.isFinite(value) ? clampSplit(value) : null;
    } catch {
      return null; // storage disabled: resizing still works for this session
    }
  });

  useEffect(() => {
    try {
      if (split == null) window.localStorage.removeItem(SPLIT_KEY);
      else window.localStorage.setItem(SPLIT_KEY, String(split));
    } catch {
      // A full or disabled localStorage must not break the sidebar.
    }
  }, [split]);

  const splitForHeight = (height: number, total: number): number => {
    if (total <= 0) return MIN_SPLIT;
    const maxPx = Math.max(MIN_UPLOAD_PX, total - LIBRARY_RESERVE_PX);
    return clampSplit(Math.min(Math.max(height, MIN_UPLOAD_PX), maxPx) / total);
  };

  const onSplitDown = (event: ReactPointerEvent<HTMLDivElement>) => {
    const aside = asideRef.current;
    const upload = uploadRef.current;
    if (!aside || !upload) return;
    event.preventDefault();
    event.currentTarget.setPointerCapture(event.pointerId);
    dragRef.current = {
      pointerId: event.pointerId,
      startY: event.clientY,
      startHeight: upload.getBoundingClientRect().height,
      total: aside.clientHeight,
    };
  };

  const onSplitMove = (event: ReactPointerEvent<HTMLDivElement>) => {
    const drag = dragRef.current;
    if (!drag || drag.pointerId !== event.pointerId) return;
    setSplit(
      splitForHeight(
        drag.startHeight + event.clientY - drag.startY,
        drag.total,
      ),
    );
  };

  const endSplitDrag = (event: ReactPointerEvent<HTMLDivElement>) => {
    const drag = dragRef.current;
    if (!drag) return;
    dragRef.current = null;
    if (event.currentTarget.hasPointerCapture(drag.pointerId)) {
      event.currentTarget.releasePointerCapture(drag.pointerId);
    }
  };

  const onSplitKey = (event: ReactKeyboardEvent<HTMLDivElement>) => {
    const aside = asideRef.current;
    const upload = uploadRef.current;
    if (!aside || !upload) return;
    if (event.key === 'Home') {
      event.preventDefault();
      setSplit(null);
      return;
    }
    const step = event.key === 'ArrowUp' ? -24 : event.key === 'ArrowDown' ? 24 : 0;
    if (!step) return;
    event.preventDefault();
    const total = aside.clientHeight;
    const height =
      split == null ? upload.getBoundingClientRect().height : split * total;
    setSplit(splitForHeight(height + step, total));
  };

  const papers = papersQuery.data ?? [];

  let libraryHint: ReactNode = null;
  if (papersQuery.isPending) {
    libraryHint = <div className="empty-hint">加载中…</div>;
  } else if (papersQuery.isError) {
    libraryHint = (
      <div className="empty-hint">
        读取文献库失败：
        {papersQuery.error instanceof Error
          ? papersQuery.error.message
          : String(papersQuery.error)}
      </div>
    );
  } else if (!papers.length) {
    libraryHint = <div className="empty-hint">还没有论文，先上传一篇 PDF</div>;
  }

  const liveText = papersQuery.isError
    ? '数据库连接失败'
    : papersQuery.isSuccess
      ? `${papers.length} 篇论文 · 数据库已连接`
      : '连接中…';

  return (
    <aside className="sidebar" ref={asideRef}>
      <div className="side-head">
        <div className="logo">
          <svg viewBox="0 0 32 32" width="22" height="22" aria-hidden="true">
            <path
              d="M16.4 3.6 27 9.9c.8.5.8 1.7 0 2.2l-3.3 2-9.4-5.7a1.3 1.3 0 0 0-1.3 0L5.4 12.1c-.8-.5-.8-1.7 0-2.2L15 3.6a1.3 1.3 0 0 1 1.4 0Z"
              fill="var(--brand)"
            />
            <path
              d="M4.5 13.2 13 18.4v3.3l-8.5-5.2c-.8-.5-.8-1.7 0-2.2l.05-.03c.31-.19.66-.36.95-.09Z"
              fill="var(--brand)"
            />
            <rect x="4.6" y="19.2" width="9.6" height="2.9" rx="1.45" fill="var(--brand)" />
            <rect x="4.6" y="23.4" width="9.6" height="2.9" rx="1.45" fill="var(--brand)" />
            <rect x="4.6" y="15" width="9.6" height="2.9" rx="1.45" fill="var(--brand)" />
          </svg>
          <span className="logo-name">Qgent</span>
        </div>
      </div>

      <div
        className={split == null ? 'side-upload' : 'side-upload resized'}
        ref={uploadRef}
        style={split == null ? undefined : { height: `${split * 100}%` }}
      >
        <UploadDropzone />
        <TaskList />
      </div>

      <div
        className="side-split"
        role="separator"
        aria-orientation="horizontal"
        aria-label="调整上传区高度"
        aria-valuemin={Math.round(MIN_SPLIT * 100)}
        aria-valuemax={Math.round(MAX_SPLIT * 100)}
        aria-valuenow={split == null ? undefined : Math.round(split * 100)}
        aria-valuetext={
          split == null ? '自动高度，双击恢复' : `占侧栏 ${Math.round(split * 100)}%`
        }
        tabIndex={0}
        title="拖动调整上传区高度，双击恢复自动"
        onPointerDown={onSplitDown}
        onPointerMove={onSplitMove}
        onPointerUp={endSplitDrag}
        onPointerCancel={endSplitDrag}
        onLostPointerCapture={() => {
          dragRef.current = null;
        }}
        onDoubleClick={() => setSplit(null)}
        onKeyDown={onSplitKey}
      >
        <span className="side-split-grip" aria-hidden="true" />
      </div>

      <div className="lib-label">
        <span>文献库</span>
        <span id="lib-count">
          {papersQuery.isSuccess ? String(papers.length) : '—'}
        </span>
      </div>

      {papersQuery.isSuccess && papers.length ? (
        <PaperList
          papers={papers}
          activeId={activeId}
          onOpen={openPaper}
          onRepair={(paperId) => repair.mutate(paperId)}
        />
      ) : (
        <div className="paper-list" id="papers">
          {libraryHint}
        </div>
      )}

      <div className="side-foot">
        <span className={papersQuery.isError ? 'dot-live off' : 'dot-live'} id="live" />
        <span id="live-text">{liveText}</span>
        <span className="side-actions">
          <button
            className="link-button"
            type="button"
            onClick={() => setUsageOpen(true)}
          >
            用量
          </button>
          {authRequired ? (
            <button
              className="link-button"
              type="button"
              title={authUser ? `退出 ${authUser.email}` : '退出'}
              onClick={() => void logout()}
            >
              退出
            </button>
          ) : null}
        </span>
      </div>

      {usageOpen ? (
        <UsageDialog onClose={() => setUsageOpen(false)} />
      ) : null}
    </aside>
  );
}
