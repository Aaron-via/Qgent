import { lazy, Suspense } from 'react';
import type { ChatMessage } from '../../store/useAppStore';

// Markdown + KaTeX are only needed once an answer exists. They stay out of the
// first-load bundle and arrive with the first assistant message.
const LazyMarkdown = lazy(() =>
  import('./Markdown').then((module) => ({ default: module.Markdown })),
);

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
      <div className="answer-head">
        <svg width="15" height="15" viewBox="0 0 24 24" fill="none" aria-hidden="true">
          <g stroke="currentColor" strokeWidth="1.7">
            <ellipse cx="12" cy="12" rx="8.1" ry="4.3" transform="rotate(45 12 12)" />
            <ellipse cx="12" cy="12" rx="8.1" ry="4.3" transform="rotate(-45 12 12)" />
          </g>
          <circle cx="12" cy="12" r="1.35" fill="currentColor" />
        </svg>
        Qgent嘻嘻
      </div>
      <div className="md">
        <Suspense fallback={<div>{message.text}</div>}>
          <LazyMarkdown text={message.text} />
        </Suspense>
      </div>
    </div>
  );
}
