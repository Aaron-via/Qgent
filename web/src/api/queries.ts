import { useMutation, useQuery } from '@tanstack/react-query';
import { api } from './client';
import { useAppStore } from '../store/useAppStore';

export function usePapers() {
  return useQuery({
    queryKey: ['papers'],
    queryFn: api.papers,
  });
}

/**
 * One ingest/repair task. Polling is a property of the query, not a component
 * timer: it stops the moment the server reports a terminal status, and it is
 * cancelled automatically when the card is removed.
 */
export function useTaskStatus(taskId: string) {
  return useQuery({
    queryKey: ['task', taskId],
    queryFn: () => api.task(taskId),
    refetchInterval: (query) =>
      query.state.data?.status === 'processing' ? 1500 : false,
    refetchOnWindowFocus: false,
    retry: 1,
  });
}

function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

export function useUpload() {
  const addTask = useAppStore((state) => state.addTask);
  const addFailedTask = useAppStore((state) => state.addFailedTask);

  return useMutation({
    mutationFn: async (files: File[]) => {
      const pdfs = files.filter((file) => file.name.toLowerCase().endsWith('.pdf'));
      // One PDF at a time: the two pipeline stages share ./pdfs, ./parsed and
      // the papers table, and MinerU is the slow part either way.
      for (const file of pdfs) {
        try {
          const started = await api.upload(file);
          addTask(started.task_id, started.filename);
        } catch (error) {
          addFailedTask(file.name, errorMessage(error));
        }
      }
    },
  });
}

export function useRepair() {
  const addTask = useAppStore((state) => state.addTask);
  const addFailedTask = useAppStore((state) => state.addFailedTask);

  return useMutation({
    mutationFn: (paperId: number) => api.repair(paperId),
    onSuccess: (started) => addTask(started.task_id, started.filename),
    onError: (error) => addFailedTask('补全', errorMessage(error)),
  });
}
