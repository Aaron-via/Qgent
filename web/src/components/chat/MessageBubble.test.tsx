import { render } from '@testing-library/react';
import { describe, expect, it } from 'vitest';
import { MessageBubble } from './MessageBubble';

describe('MessageBubble trace', () => {
  it('folds pre-answer reasoning and tool calls into a collapsed card', () => {
    const { container } = render(
      <MessageBubble
        message={{
          role: 'assistant',
          text: 'BLEU 是 28.4。',
          trace: [
            { kind: 'thinking', text: '先查实验表' },
            { kind: 'tool', name: 'execute_sql', arguments: 'SELECT 1' },
          ],
        }}
      />,
    );

    const card = container.querySelector('details.thinking-card');
    expect(card).not.toBeNull();
    // Closed by default: the answer is what the reader came for.
    expect(card).not.toHaveAttribute('open');
    expect(card?.textContent).toContain('思考过程');
    expect(card?.textContent).toContain('1 段思考');
    expect(card?.textContent).toContain('1 次工具调用');
    expect(card?.textContent).toContain('先查实验表');
    expect(card?.textContent).toContain('execute_sql');
  });

  it('omits the card for answers without a trace', () => {
    const { container } = render(
      <MessageBubble message={{ role: 'assistant', text: '直接回答' }} />,
    );
    expect(container.querySelector('.thinking-card')).toBeNull();
  });

  it('lists the tool evidence paths in a collapsed source card', () => {
    const { container } = render(
      <MessageBubble
        message={{
          role: 'assistant',
          text: 'SupCon 在 CIFAR-10 上达到 96.0%。',
          sources: [
            {
              paper_id: 9,
              title: 'Supervised Contrastive Learning',
              evidence_path:
                'Section: 4.1 Classification Accuracy, Block Index: 1',
              snippet: 'model_name=SupCon, value=96.0',
              tool: 'execute_sql',
            },
          ],
        }}
      />,
    );

    const card = container.querySelector('details.sources-card');
    expect(card).not.toBeNull();
    expect(card).not.toHaveAttribute('open');
    expect(card?.textContent).toContain('本次检索来源');
    expect(card?.textContent).toContain('1 条');
    expect(card?.textContent).toContain('§ 4.1 Classification Accura');
    expect(card?.textContent).toContain('B1');
    expect(card?.textContent).toContain('model_name=SupCon');
  });

  it('omits the source card when the tools returned no evidence path', () => {
    const { container } = render(
      <MessageBubble message={{ role: 'assistant', text: '直接回答' }} />,
    );
    expect(container.querySelector('.sources-card')).toBeNull();
  });
});