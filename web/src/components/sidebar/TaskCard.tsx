import { useEffect, useState } from 'react';
import { useQueryClient } from '@tanstack/react-query';
import { api } from '../../api/client';
import { useTaskStatus } from '../../api/queries';
import { useAppStore } from '../../store/useAppStore';
import {
  KIND_CLASS,
  STAGES,
  stepStates,
  type StepStatus,
} from '../../lib/stages';

interface Props {
  taskId: string;
  filename: string;
}

function stepClass(status: StepStatus): string {
  return status ? `step ${status}` : 'step';
}

export function FailedCard({
  filename,
  message,
  onRemove,
}: {
  filename: string;
  message: string;
  onRemove: () => void;
}) {
  return (
    <div className="task">
      <div className="task-top">
        <span className="task-name">{filename}</span>
        <button className="task-x" title="移除" onClick={onRemove}>
          ✕
        </button>
      </div>
      <div className="bar failed">
        <i />
      </div>
      <div className="task-msg failed">上传失败 · {message}</div>
    </div>
  );
}

export function TaskCard({ taskId, filename }: Props) {
  const query = useTaskStatus(taskId);
  const removeTask = useAppStore((state) => state.removeTask);
  const openPaper = useAppStore((state) => state.openPaper);
  const queryClient = useQueryClient();

  const [confirmOpen, setConfirmOpen] = useState(false);
  const [cancelling, setCancelling] = useState(false);
  const [cancelError, setCancelError] = useState('');

  const task = query.data;
  const status = task?.status;
  const stage = task?.stage;
  const paperId = task?.paper_id;

  useEffect(() => {
    if (status !== 'done') return;
    void queryClient.invalidateQueries({ queryKey: ['papers'] });
    if (paperId != null) openPaper(paperId);
    if (stage !== 'partial') {
      const timer = window.setTimeout(() => removeTask(taskId), 4000);
      return () => window.clearTimeout(timer);
    }
  }, [status, stage, paperId, queryClient, openPaper, removeTask, taskId]);

  if (query.isError && !task) {
    return (
      <FailedCard
        filename={filename}
        message={`查询任务状态失败：${query.error.message}`}
        onRemove={() => removeTask(taskId)}
      />
    );
  }

  const failed = status === 'failed';
  const currentStage = failed ? 'failed' : (stage ?? 'queued');
  const [label, kind] = STAGES[currentStage];
  const steps = failed ? stepStates('failed') : stepStates(currentStage);
  const kindClass = failed ? KIND_CLASS.failed : KIND_CLASS[kind];
  const message = task?.error || task?.message || '已保存，等待后台处理…';

  // Ingest can be cancelled while queued, parsing or extracting. The
  // extraction pipeline keeps its rows in memory until one final transaction,
  // so a kill mid-way commits nothing; if the commit won the race, the worker
  // keeps the paper and marks the task done. A repair is never cancellable:
  // its files belong to an existing paper.
  const cancellable =
    task?.kind === 'ingest' &&
    task.status === 'processing' &&
    (task.stage === 'queued' ||
      task.stage === 'parsing' ||
      task.stage === 'extracting');

  const requestClose = () => {
    if (cancellable) {
      setCancelError('');
      setConfirmOpen(true);
      return;
    }
    removeTask(taskId);
  };

  const doCancel = async () => {
    setCancelling(true);
    setCancelError('');
    try {
      await api.cancelTask(taskId);
      removeTask(taskId);
    } catch (error) {
      setCancelError(error instanceof Error ? error.message : '终止失败');
    } finally {
      setCancelling(false);
    }
  };

  return (
    <>
      <div className="task">
        <div className="task-top">
          <span className="task-name">{filename}</span>
          <button
            className="task-x"
            title={cancellable ? '终止入库' : '移除'}
            onClick={requestClose}
          >
            ✕
          </button>
        </div>
        <div className="steps">
          <span className={stepClass(steps.parse)} data-step="parse">
            <span className="step-dot" />
            解析
          </span>
          <span className={stepClass(steps.extract)} data-step="extract">
            <span className="step-dot" />
            入库
          </span>
        </div>
        <div className={`bar${kindClass}`}>
          <i />
        </div>
        <div className={`task-msg${kindClass}`}>
          {label}
          {message ? ` · ${message}` : ''}
        </div>
      </div>

      {confirmOpen ? (
        <div
          className="modal-backdrop"
          role="presentation"
          onClick={() => {
            if (!cancelling) setConfirmOpen(false);
          }}
        >
          <div
            className="modal"
            role="dialog"
            aria-modal="true"
            aria-labelledby={`cancel-title-${taskId}`}
            onClick={(event) => event.stopPropagation()}
          >
            <h3 id={`cancel-title-${taskId}`}>终止入库？</h3>
            <p>
              将停止解析/抽取，并删除已上传的 PDF、解析产物和这条任务记录。
              已经入库的论文，以及抽取刚好完成时写入的数据，会保留。
            </p>
            {cancelError ? <div className="auth-error">{cancelError}</div> : null}
            <div className="modal-actions">
              <button
                type="button"
                className="modal-secondary"
                onClick={() => setConfirmOpen(false)}
                disabled={cancelling}
              >
                继续等待
              </button>
              <button
                type="button"
                className="modal-danger"
                onClick={() => void doCancel()}
                disabled={cancelling}
              >
                {cancelling ? '正在终止…' : '终止入库'}
              </button>
            </div>
          </div>
        </div>
      ) : null}
    </>
  );
}
