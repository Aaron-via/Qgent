import { fireEvent, render, screen } from '@testing-library/react';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { describe, expect, it, vi } from 'vitest';
import type { Task } from '../../api/types';
import { useTaskStatus } from '../../api/queries';
import { TaskCard } from './TaskCard';

vi.mock('../../api/queries', () => ({
  useTaskStatus: vi.fn(),
}));

const task: Task = {
  task_id: '11111111-1111-1111-1111-111111111111',
  kind: 'ingest',
  status: 'processing',
  stage: 'parsing',
  filename: 'paper.pdf',
  message: 'MinerU 解析 PDF…',
  log: [],
  error: null,
  paper_id: null,
  title: null,
};

function renderCard(value: Task) {
  vi.mocked(useTaskStatus).mockReturnValue({
    data: value,
    isError: false,
    error: null,
  } as never);
  const client = new QueryClient();
  return render(
    <QueryClientProvider client={client}>
      <TaskCard taskId={value.task_id} filename={value.filename} />
    </QueryClientProvider>,
  );
}

describe('TaskCard cancellation', () => {
  it('asks before aborting a parsing ingest', () => {
    renderCard(task);
    fireEvent.click(screen.getByTitle('终止入库'));
    expect(screen.getByText('终止入库？')).toBeInTheDocument();
    expect(screen.getByText('继续等待')).toBeInTheDocument();
  });

  it('closes the confirmation without cancelling', () => {
    renderCard(task);
    fireEvent.click(screen.getByTitle('终止入库'));
    fireEvent.click(screen.getByText('继续等待'));
    expect(screen.queryByText('终止入库？')).not.toBeInTheDocument();
  });

  it('offers cancellation during extraction too', () => {
    renderCard({ ...task, stage: 'extracting' });
    expect(screen.getByTitle('终止入库')).toBeInTheDocument();
  });

  it('does not offer cancellation for a repair', () => {
    renderCard({ ...task, kind: 'repair', stage: 'repairing' });
    expect(screen.queryByTitle('终止入库')).not.toBeInTheDocument();
    expect(screen.getByTitle('移除')).toBeInTheDocument();
  });
});
