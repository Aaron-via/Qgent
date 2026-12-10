import { useState, type ReactNode } from 'react';
import { usePapers, useRepair } from '../../api/queries';
import { useAppStore } from '../../store/useAppStore';
import { useAuth } from '../auth/authContext';
import { PaperList } from './PaperList';
import { TaskList } from './TaskList';
import { UploadDropzone } from './UploadDropzone';
import { UsageDialog } from './UsageDialog';

export function Sidebar() {
  const papersQuery = usePapers();
  const { required: authRequired, user: authUser, logout } = useAuth();
  const [usageOpen, setUsageOpen] = useState(false);
  const activeId = useAppStore((state) => state.activeId);
  const openPaper = useAppStore((state) => state.openPaper);
  const repair = useRepair();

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
    <aside className="sidebar">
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
          <span className="logo-name">Qgent 嘻嘻</span>
        </div>
      </div>

      <div className="side-upload">
        <UploadDropzone />
        <TaskList />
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
