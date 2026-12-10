import { create } from 'zustand';
import { createJSONStorage, persist } from 'zustand/middleware';
import type { Citation } from '../api/types';

export interface ChatMessage {
  role: 'user' | 'assistant' | 'error';
  text: string;
  citations?: Citation[];
}

export interface TrackedTask {
  id: string;
  filename: string;
  /** Set when the request failed before the server minted a task id. */
  error?: string;
}

export const MULTI_KEY = '__multi__';
export const EMPTY_MESSAGES: ChatMessage[] = [];

export type Mode = 'single' | 'multi';

interface AppState {
  mode: Mode;
  activeId: number | null;
  /** thread key -> messages. Key is MULTI_KEY or the paper id as a string. */
  threads: Record<string, ChatMessage[]>;
  pending: Record<string, boolean>;
  tasks: TrackedTask[];

  setMode(mode: Mode): void;
  openPaper(id: number | null): void;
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
      threads: {},
      pending: {},
      tasks: [],

      setMode: (mode) => set({ mode }),
      openPaper: (activeId) => set({ activeId }),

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
