import { useCallback, useEffect, useRef, useState } from 'react';
import { api } from '../../api/client';
import type { StreamTool } from '../../api/types';
import {
  threadKey as keyFor,
  useAppStore,
  type TraceEntry,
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
  const [draft, setDraft] = useState('');
  const [tools, setTools] = useState<StreamTool[]>([]);
  // How many tools were already on screen when the current thinking segment
  // started. Everything after that index came later and renders below it, so
  // the live area stays in the order things actually happened.
  const [toolsBefore, setToolsBefore] = useState(0);
  // Refs, not state: the SSE callbacks and the final message are built in one
  // async function, so reading state there would see the render-time value.
  const draftRef = useRef('');
  const toolsRef = useRef<StreamTool[]>([]);
  const traceRef = useRef<TraceEntry[]>([]);
  // True once the text before a tool call has been filed as thinking. The next
  // delta starts a new segment and replaces it on screen; the old segment is
  // already in traceRef and reappears in the collapsed card.
  const liveDone = useRef(false);

  const threadKey = keyFor(mode, activeId);
  const pending = threadKey != null && Boolean(pendingMap[threadKey]);

  // SSE chunks can arrive faster than the display refresh. Coalescing them
  // into one render per ~16ms (a display frame) keeps the Markdown re-parse
  // smooth instead of re-laying out the answer for every token.
  const flushTimer = useRef<number | null>(null);
  const stopFlush = useCallback(() => {
    if (flushTimer.current != null) {
      window.clearTimeout(flushTimer.current);
      flushTimer.current = null;
    }
  }, []);
  const flushDraft = useCallback(() => {
    stopFlush();
    setDraft(draftRef.current);
  }, [stopFlush]);
  const scheduleDraft = useCallback(() => {
    if (flushTimer.current != null) return;
    flushTimer.current = window.setTimeout(() => {
      flushTimer.current = null;
      setDraft(draftRef.current);
    }, 16);
  }, []);

  useEffect(() => stopFlush, [stopFlush]);

  const ask = useCallback(
    async (text: string) => {
      const trimmed = text.trim();
      if (threadKey == null || !trimmed || pendingMap[threadKey]) return;

      appendMessage(threadKey, { role: 'user', text: trimmed });
      setPending(threadKey, true);
      stopFlush();
      draftRef.current = '';
      setDraft('');
      setTools([]);
      setToolsBefore(0);
      toolsRef.current = [];
      traceRef.current = [];
      liveDone.current = false;

      const paperId = mode === 'multi' ? null : activeId;
      let sawStream = false;
      try {
        const result = await api.chatStream(paperId, trimmed, {
          onStart: () => {
            sawStream = true;
          },
          onDelta: (chunk) => {
            sawStream = true;
            if (liveDone.current) {
              // New thinking segment: the previous one makes way now, and is
              // already preserved for the final card. Tools seen so far move
              // above the new text, matching the order they arrived in.
              liveDone.current = false;
              setToolsBefore(toolsRef.current.length);
              draftRef.current = chunk;
            } else {
              draftRef.current += chunk;
            }
            scheduleDraft();
          },
          onTool: (tool) => {
            sawStream = true;
            // Put the narration on screen in full before filing it away.
            flushDraft();
            const narration = draftRef.current.trim();
            draftRef.current = '';
            if (narration) {
              traceRef.current.push({ kind: 'thinking', text: narration });
            }
            traceRef.current.push({ kind: 'tool', ...tool });
            liveDone.current = true;
            toolsRef.current = [...toolsRef.current, tool];
            setTools(toolsRef.current);
          },
        });
        appendMessage(threadKey, {
          role: 'assistant',
          text: result.reply,
          citations: result.citations,
          sources: result.sources,
          trace: traceRef.current.length ? [...traceRef.current] : undefined,
        });
      } catch (error) {
        if (!sawStream) {
          // Older server or a proxy that buffers SSE: keep the plain
          // endpoint working as a fallback.
          try {
            const result = await api.chat(paperId, trimmed);
            appendMessage(threadKey, {
              role: 'assistant',
              text: result.reply,
              citations: result.citations,
              sources: result.sources,
            });
          } catch (fallbackError) {
            appendMessage(threadKey, {
              role: 'error',
              text:
                fallbackError instanceof Error
                  ? fallbackError.message
                  : String(fallbackError),
            });
          }
        } else {
          appendMessage(threadKey, {
            role: 'error',
            text: error instanceof Error ? error.message : String(error),
          });
        }
      } finally {
        stopFlush();
        draftRef.current = '';
        setDraft('');
        setTools([]);
        setToolsBefore(0);
        toolsRef.current = [];
        traceRef.current = [];
        liveDone.current = false;
        setPending(threadKey, false);
      }
    },
    [
      threadKey,
      mode,
      activeId,
      appendMessage,
      setPending,
      pendingMap,
      stopFlush,
      flushDraft,
      scheduleDraft,
    ],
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
          draft={draft}
          tools={tools}
          toolsBefore={toolsBefore}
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
