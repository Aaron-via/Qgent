import { lazy, Suspense } from 'react';
import type { SourceRef } from '../../api/types';
import { parseCitation } from '../../lib/citations';
import type { ChatMessage, TraceEntry } from '../../store/useAppStore';
import { CitationBadge } from './CitationBadge';

// Markdown + KaTeX are only needed once an answer exists. They stay out of the
// first-load bundle and arrive with the first assistant message.
const LazyMarkdown = lazy(() =>
  import('./Markdown').then((module) => ({ default: module.Markdown })),
);

function SourcesCard({ sources }: { sources: SourceRef[] }) {
  return (
    <details className="sources-card">
      <summary>
        <span className="sources-title">本次检索来源</span>
        <span className="sources-meta">{sources.length} 条</span>
      </summary>
      <ul className="sources-list">
        {sources.map((source, index) => {
          const cite = {
            ...parseCitation(source.evidence_path),
            paperId: source.paper_id,
            paper: source.title,
          };
          return (
            <li
              className="source-row"
              key={`${source.paper_id ?? 'x'}-${source.evidence_path}-${index}`}
            >
              <CitationBadge
                cite={cite}
                query={source.from_content ? source.snippet : undefined}
              />
              {source.snippet ? (
                <span className="source-snippet">{source.snippet}</span>
              ) : null}
            </li>
          );
        })}
      </ul>
    </details>
  );
}

function ThinkingCard({ trace }: { trace: TraceEntry[] }) {
  const thinkingCount = trace.filter((entry) => entry.kind === 'thinking').length;
  const toolCount = trace.length - thinkingCount;
  const meta = [
    thinkingCount ? `${thinkingCount} 段思考` : '',
    toolCount ? `${toolCount} 次工具调用` : '',
  ]
    .filter(Boolean)
    .join(' · ');

  return (
    <details className="thinking-card">
      <summary>
        <span className="thinking-title">思考过程</span>
        <span className="thinking-meta">{meta}</span>
      </summary>
      <div className="thinking-body">
        {trace.map((entry, index) =>
          entry.kind === 'thinking' ? (
            <p className="thinking-seg" key={`thinking-${index}`}>
              {entry.text}
            </p>
          ) : (
            <div className="tool-trace" key={`tool-${index}`}>
              <span className="tool-name">🛠 {entry.name}</span>
              <code>{entry.arguments}</code>
            </div>
          ),
        )}
      </div>
    </details>
  );
}

export function MessageBubble({ message }: { message: ChatMessage }) {
  if (message.role === 'user') {
    return <div className="bubble-user">{message.text}</div>;
  }

  if (message.role === 'error') {
    return (
      <div className="bubble-error">
        <span className="icon">
          <svg
            width="18"
            height="18"
            viewBox="0 0 24 24"
            fill="none"
            stroke="currentColor"
            strokeWidth="1.75"
            strokeLinecap="round"
            strokeLinejoin="round"
          >
            <path d="M10.3 3.9 1.8 18a2 2 0 0 0 1.7 3h17a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0Z" />
            <path d="M12 9v4m0 4h.01" />
          </svg>
        </span>
        <div>{message.text}</div>
      </div>
    );
  }

  return (
    <div>
      {message.trace?.length ? <ThinkingCard trace={message.trace} /> : null}
      <div className="answer-head">
        <svg width="15" height="15" viewBox="0 0 24 24" fill="none" aria-hidden="true">
          <g stroke="currentColor" strokeWidth="1.7">
            <ellipse cx="12" cy="12" rx="8.1" ry="4.3" transform="rotate(45 12 12)" />
            <ellipse cx="12" cy="12" rx="8.1" ry="4.3" transform="rotate(-45 12 12)" />
          </g>
          <circle cx="12" cy="12" r="1.35" fill="currentColor" />
        </svg>
        Qgent
      </div>
      <div className="md">
        <Suspense fallback={<div>{message.text}</div>}>
          <LazyMarkdown text={message.text} />
        </Suspense>
      </div>
      {message.sources?.length ? (
        <SourcesCard sources={message.sources} />
      ) : null}
    </div>
  );
}
