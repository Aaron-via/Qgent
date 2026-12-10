import { useQuery } from '@tanstack/react-query';
import { api } from '../../api/client';

export function UsageDialog({ onClose }: { onClose: () => void }) {
  const usage = useQuery({
    queryKey: ['usage'],
    queryFn: api.usage,
    retry: 0,
  });

  return (
    <div
      className="modal-backdrop"
      role="presentation"
      onClick={onClose}
    >
      <div
        className="modal"
        role="dialog"
        aria-modal="true"
        aria-labelledby="usage-title"
        onClick={(event) => event.stopPropagation()}
      >
        <h3 id="usage-title">今日用量</h3>
        {usage.isPending ? (
          <p>读取中…</p>
        ) : usage.isError ? (
          <div className="auth-error">
            {usage.error instanceof Error ? usage.error.message : '读取用量失败'}
          </div>
        ) : usage.data ? (
          <div className="usage-grid">
            <div>
              <span>调用次数</span>
              <strong>{usage.data.calls}</strong>
            </div>
            <div>
              <span>Tokens</span>
              <strong>{usage.data.tokens.toLocaleString()}</strong>
            </div>
            <div>
              <span>每日上限</span>
              <strong>
                {usage.data.limit
                  ? usage.data.limit.toLocaleString()
                  : '不限'}
              </strong>
            </div>
            <div>
              <span>估算成本</span>
              <strong>{usage.data.cost.toFixed(4)}</strong>
            </div>
          </div>
        ) : null}
        <p className="usage-note">
          成本按 LLM_INPUT_COST_PER_MILLION / LLM_OUTPUT_COST_PER_MILLION
          估算；价格为 0 时只统计 token。
        </p>
        <div className="modal-actions">
          <button type="button" className="modal-secondary" onClick={onClose}>
            关闭
          </button>
        </div>
      </div>
    </div>
  );
}
