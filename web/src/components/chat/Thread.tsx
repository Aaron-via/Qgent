import { lazy, Suspense, useEffect, type RefObject } from 'react';
import type { StreamTool } from '../../api/types';
import {
  EMPTY_MESSAGES,
  useAppStore,
  type Mode,
} from '../../store/useAppStore';
import { MessageBubble } from './MessageBubble';

// The streamed answer uses the same renderer as the final one, so Markdown,
// tables, KaTeX and citation badges appear while the text is still arriving
// instead of flipping from plain text once `final` lands.
const LazyMarkdown = lazy(() =>
  import('./Markdown').then((module) => ({ default: module.Markdown })),
);

const SUGGESTIONS: Record<Mode, string[]> = {
  single: [
    '这篇论文的核心贡献是什么？',
    '主实验在哪些数据集上做了对比，结果如何？',
    '作者声明了哪些局限性（limitation）？',
    '方法部分的关键设计是什么？',
  ],
  multi: [
    '库里这些论文的核心贡献分别是什么？',
    '把各篇论文的主实验结果放在一张表里对比',
    '这些论文的方法有什么共同点和不同点？',
    '哪些论文提到了相同的局限性？',
  ],
};

interface Props {
  threadKey: string | null;
  mode: Mode;
  scrollRef: RefObject<HTMLDivElement>;
  onAsk: (text: string) => void;
  draft?: string;
  tools?: StreamTool[];
  /** Tools that arrived before the current draft; the rest came after it. */
  toolsBefore?: number;
}

export function Thread({
  threadKey,
  mode,
  scrollRef,
  onAsk,
  draft = '',
  tools = [],
  toolsBefore = 0,
}: Props) {
  const messages = useAppStore((state) =>
    threadKey ? (state.threads[threadKey] ?? EMPTY_MESSAGES) : EMPTY_MESSAGES,
  );
  const pending = useAppStore((state) =>
    threadKey ? Boolean(state.pending[threadKey]) : false,
  );
  const multi = mode === 'multi';

  const renderTool = (tool: StreamTool, index: number) => (
    <div className="tool-trace" key={`${tool.name}-${index}`}>
      <span className="tool-name">🛠 {tool.name}</span>
      <code>{tool.arguments}</code>
    </div>
  );

  useEffect(() => {
    const element = scrollRef.current;
    if (element) element.scrollTop = element.scrollHeight;
  }, [
    messages.length,
    pending,
    threadKey,
    scrollRef,
    draft.length,
    tools.length,
    toolsBefore,
  ]);

  if (threadKey == null) {
    return (
      <div className="thread" id="thread">
        <div className="starter">
          <h2>选择一篇论文开始</h2>
          <p>问题会通过 Text-to-SQL + 向量检索回答，每句话都带溯源引用。</p>
        </div>
      </div>
    );
  }

  return (
    <div className="thread" id="thread">
      {!messages.length && !pending ? (
        <div className="starter">
          <h2>{multi ? '跨库提问' : '就这篇论文提问'}</h2>
          <p>
            {multi
              ? '同时检索库里所有论文，每条结论都标明出自哪一篇，点击引用即可打开原文。'
              : '回答只来自数据库中的解析结果，不补充模型自身记忆。'}
          </p>
          <div className="chips">
            {SUGGESTIONS[multi ? 'multi' : 'single'].map((text) => (
              <button
                key={text}
                className="chip"
                data-ask={text}
                onClick={() => onAsk(text)}
              >
                {text}
              </button>
            ))}
          </div>
        </div>
      ) : null}

      {messages.map((message, index) => (
        <MessageBubble key={index} message={message} />
      ))}

      {tools.slice(0, toolsBefore).map((tool, index) => renderTool(tool, index))}

      {draft ? (
        <div className="md stream-answer">
          <Suspense fallback={<div className="bubble-stream">{draft}</div>}>
            <LazyMarkdown text={draft} />
          </Suspense>
        </div>
      ) : null}

      {tools.slice(toolsBefore).map((tool, index) =>
        renderTool(tool, toolsBefore + index),
      )}

      {pending && !draft ? (
        <div className="activity">
          <span className="hourglass">⏳</span>
          <span className="text-shimmer">正在检索实验表、声明与正文…</span>
        </div>
      ) : null}
    </div>
  );
}
