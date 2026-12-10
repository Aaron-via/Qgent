import { useCallback, useRef } from 'react';
import { api } from '../../api/client';
import {
  threadKey as keyFor,
  useAppStore,
} from '../../store/useAppStore';
import { Composer } from './Composer';
import { ModeSwitch } from './ModeSwitch';
import { Thread } from './Thread';

export function ChatPane() {
  const mode = useAppStore((state) => state.mode);
  const activeId = useAppStore((state) => state.activeId);
  const appendMessage = useAppStore((state) => state.appendMessage);
  const setPending = useAppStore((state) => state.setPending);
  const pendingMap = useAppStore((state) => state.pending);
  const scrollRef = useRef<HTMLDivElement>(null);

  const threadKey = keyFor(mode, activeId);
  const pending = threadKey != null && Boolean(pendingMap[threadKey]);

  const ask = useCallback(
    async (text: string) => {
      const trimmed = text.trim();
      if (threadKey == null || !trimmed || pendingMap[threadKey]) return;

      appendMessage(threadKey, { role: 'user', text: trimmed });
      setPending(threadKey, true);
      try {
        const result = await api.chat(
          mode === 'multi' ? null : activeId,
          trimmed,
        );
        appendMessage(threadKey, {
          role: 'assistant',
          text: result.reply,
          citations: result.citations,
        });
      } catch (error) {
        appendMessage(threadKey, {
          role: 'error',
          text: error instanceof Error ? error.message : String(error),
        });
      } finally {
        setPending(threadKey, false);
      }
    },
    [threadKey, mode, activeId, appendMessage, setPending, pendingMap],
  );

  const scope =
    threadKey == null
      ? '未选择论文'
      : mode === 'multi'
        ? '多篇全局 · 跨库'
        : `paper_id = ${threadKey}`;

  return (
    <section className="pane chat">
      <div className="pane-head">
        <svg width="17" height="17" viewBox="0 0 24 24" fill="none" aria-hidden="true">
          <g stroke="var(--brand)" strokeWidth="1.7">
            <ellipse cx="12" cy="12" rx="8.1" ry="4.3" transform="rotate(45 12 12)" />
            <ellipse cx="12" cy="12" rx="8.1" ry="4.3" transform="rotate(-45 12 12)" />
          </g>
          <circle cx="12" cy="12" r="1.35" fill="var(--brand)" />
        </svg>
        <div className="pane-title">论文问答</div>
        <ModeSwitch />
        <span className="pane-note" id="chat-scope">
          {scope}
        </span>
      </div>

      <div className="chat-scroll" id="chat-scroll" ref={scrollRef}>
        <Thread
          threadKey={threadKey}
          mode={mode}
          scrollRef={scrollRef}
          onAsk={ask}
        />
      </div>

      <Composer
        threadKey={threadKey}
        mode={mode}
        pending={pending}
        onSend={ask}
      />
    </section>
  );
}
