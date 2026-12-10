import { create } from 'zustand';
import { createJSONStorage, persist } from 'zustand/middleware';
import type { Citation, SourceRef } from '../api/types';

export interface ChatMessage {
  role: 'user' | 'assistant' | 'error';
  text: string;
  citations?: Citation[];
  /** Evidence paths the tools returned, shown as a collapsible source list. */
  sources?: SourceRef[];
  /**
   * Pre-answer narration and the tool calls it accompanied, in order. The
   * model's streamed text before each tool call is reasoning, not the answer;
   * keeping it here lets the bubble show one collapsed card afterwards.
   */
  trace?: TraceEntry[];
}

export type TraceEntry =
  | { kind: 'thinking'; text: string }
  | { kind: 'tool'; name: string; arguments: string };

export interface TrackedTask {
  id: string;
  filename: string;
  /** Set when the request failed before the server minted a task id. */
  error?: string;
}

export const MULTI_KEY = '__multi__';
export const EMPTY_MESSAGES: ChatMessage[] = [];

export type Mode = 'single' | 'multi';

export interface CitationTarget {
  paperId: number;
  section: string;
  /** One block ("4") or several ("0, 2"); null when only a section is cited. */
  block: string | null;
  /** Tool snippet, used to find the exact page before falling back to the section. */
  query?: string;
  /** Changes on every click, so re-clicking the same badge still jumps. */
  nonce: number;
}

interface AppState {
  mode: Mode;
  activeId: number | null;
  /** Set by a citation click; the PDF viewer consumes it and clears it. */
  citationTarget: CitationTarget | null;
  /** thread key -> messages. Key is MULTI_KEY or the paper id as a string. */
  threads: Record<string, ChatMessage[]>;
  pending: Record<string, boolean>;
  tasks: TrackedTask[];

  setMode(mode: Mode): void;
  openPaper(id: number | null): void;
  setCitationTarget(target: CitationTarget): void;
  clearCitationTarget(): void;
  appendMessage(key: string, message: ChatMessage): void;
  setPending(key: string, pending: boolean): void;
  addTask(id: string, filename: string): void;
  addFailedTask(filename: string, error: string): void;
  removeTask(id: string): void;
}

let localFailureId = 0;

export function threadKey(mode: Mode, activeId: number | null): string | null {
  if (mode === 'multi') return MULTI_KEY;
  return activeId == null ? null : String(activeId);
}

export const useAppStore = create<AppState>()(
  persist(
    (set) => ({
      mode: 'single',
      activeId: null,
      citationTarget: null,
      threads: {},
      pending: {},
      tasks: [],

      setMode: (mode) => set({ mode }),
      openPaper: (activeId) => set({ activeId }),
      setCitationTarget: (citationTarget) => set({ citationTarget }),
      clearCitationTarget: () => set({ citationTarget: null }),

      appendMessage: (key, message) =>
        set((state) => ({
          threads: {
            ...state.threads,
            [key]: [...(state.threads[key] ?? []), message],
          },
        })),

      setPending: (key, pending) =>
        set((state) => ({
          pending: { ...state.pending, [key]: pending },
        })),

      addTask: (id, filename) =>
        set((state) =>
          state.tasks.some((task) => task.id === id)
            ? state
            : { tasks: [{ id, filename }, ...state.tasks] },
        ),

      addFailedTask: (filename, error) =>
        set((state) => ({
          tasks: [
            { id: `local-${++localFailureId}`, filename, error },
            ...state.tasks,
          ],
        })),

      removeTask: (id) =>
        set((state) => ({ tasks: state.tasks.filter((task) => task.id !== id) })),
    }),
    {
      name: 'qgent-app',
      // sessionStorage: a refresh keeps the conversations and the open paper
      // for the tab, but a new tab starts clean. Pending requests and task
      // cards are deliberately not persisted -- they belong to this page.
      storage: createJSONStorage(() => sessionStorage),
      partialize: (state) => ({
        mode: state.mode,
        activeId: state.activeId,
        threads: state.threads,
      }),
    },
  ),
);
