import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { api } from '../../api/client';
import { useAppStore } from '../../store/useAppStore';
import { ChatPane } from './ChatPane';

vi.mock('../../api/client', () => ({
  api: { chatStream: vi.fn(), chat: vi.fn() },
}));

function deferred() {
  let resolve!: () => void;
  const promise = new Promise<void>((done) => {
    resolve = done;
  });
  return { promise, resolve };
}

describe('ChatPane streaming trace', () => {
  beforeEach(() => {
    useAppStore.setState({
      mode: 'single',
      activeId: 4,
      threads: {},
      pending: {},
      tasks: [],
    });
    vi.mocked(api.chatStream).mockReset();
    vi.mocked(api.chat).mockReset();
  });

  it('keeps narration during a tool call, replaces it on the next segment, then folds everything into the card', async () => {
    const first = deferred();
    const second = deferred();
    const third = deferred();
    const fourth = deferred();

    vi.mocked(api.chatStream).mockImplementation(
      async (_paperId, _message, handlers) => {
        handlers.onStart?.();
        handlers.onDelta?.('先看实验表');
        await first.promise;
        handlers.onTool?.({
          name: 'execute_sql',
          arguments: 'SELECT * FROM experiments',
        });
        await second.promise;
        handlers.onDelta?.('再查 claim 表');
        await third.promise;
        handlers.onTool?.({
          name: 'search_claims',
          arguments: '{"query":"bleu"}',
        });
        await fourth.promise;
        // From here on the model is writing the answer, not reasoning.
        handlers.onDelta?.('BLEU 是 28.4。');
        return { reply: 'BLEU 是 28.4。', citations: [] };
      },
    );

    render(<ChatPane />);
    fireEvent.click(screen.getByText('这篇论文的核心贡献是什么？'));

    await waitFor(() =>
      expect(screen.getByText('先看实验表')).toBeInTheDocument(),
    );

    // The first tool call starts, but the narration stays on screen.
    first.resolve();
    await waitFor(() => expect(screen.getByText(/execute_sql/)).toBeInTheDocument());
    expect(screen.getByText('先看实验表')).toBeInTheDocument();

    // The next thinking segment replaces it on screen...
    second.resolve();
    await waitFor(() => expect(screen.getByText('再查 claim 表')).toBeInTheDocument());
    expect(screen.queryByText('先看实验表')).toBeNull();

    // ...and also stays put while the second tool runs.
    third.resolve();
    await waitFor(() => expect(screen.getByText(/search_claims/)).toBeInTheDocument());
    expect(screen.getByText('再查 claim 表')).toBeInTheDocument();

    // The final answer folds every completed reasoning segment and tool call
    // into one card, and does not mistake the answer itself for reasoning.
    fourth.resolve();
    await waitFor(() => {
      const card = document.querySelector('details.thinking-card');
      expect(card).not.toBeNull();
      expect(card?.textContent).toContain('先看实验表');
      expect(card?.textContent).toContain('再查 claim 表');
      expect(card?.textContent).toContain('execute_sql');
      expect(card?.textContent).toContain('search_claims');
      expect(card?.textContent).not.toContain('BLEU 是 28.4。');
    });
    expect(
      document.querySelector('details.thinking-card'),
    ).not.toHaveAttribute('open');
    expect(screen.getByText('BLEU 是 28.4。')).toBeInTheDocument();
  });

  it('renders the streaming draft as Markdown before the final event', async () => {
    const gate = deferred();

    vi.mocked(api.chatStream).mockImplementation(
      async (_paperId, _message, handlers) => {
        handlers.onStart?.();
        handlers.onDelta?.('**粗体** 和公式 $E = mc^2$ 已经在生成中');
        await gate.promise;
        return {
          reply: '**粗体** 和公式 $E = mc^2$ 已经在生成中',
          citations: [],
        };
      },
    );

    render(<ChatPane />);
    fireEvent.click(screen.getByText('这篇论文的核心贡献是什么？'));

    // Still streaming (`final` has not arrived), yet the formatting is live.
    await waitFor(() => expect(screen.getByText('粗体').tagName).toBe('STRONG'));
    expect(document.querySelector('.stream-answer .katex')).not.toBeNull();

    gate.resolve();
    await waitFor(() => expect(screen.getByText('粗体')).toBeInTheDocument());
  });
});