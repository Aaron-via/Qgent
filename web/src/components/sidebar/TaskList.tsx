import { useEffect } from 'react';
import { useQuery } from '@tanstack/react-query';
import { api } from '../../api/client';
import { useAppStore } from '../../store/useAppStore';
import { FailedCard, TaskCard } from './TaskCard';

export function TaskList() {
  const tasks = useAppStore((state) => state.tasks);
  const removeTask = useAppStore((state) => state.removeTask);
  const addTask = useAppStore((state) => state.addTask);

  // Task cards live in memory; after a reload the server is the only place
  // that still knows a queued/running ingest exists. Fetch it once on mount
  // and merge it back into the store. Deliberately not polling: a card the
  // user just dismissed must not be resurrected a second later.
  const active = useQuery({
    queryKey: ['activeTasks'],
    queryFn: api.activeTasks,
    staleTime: 0,
    retry: 0,
    refetchOnReconnect: false,
  });

  useEffect(() => {
    for (const task of active.data ?? []) {
      addTask(task.task_id, task.filename);
    }
  }, [active.data, addTask]);

  return (
    <div id="tasks">
      {tasks.map((task) =>
        task.error ? (
          <FailedCard
            key={task.id}
            filename={task.filename}
            message={task.error}
            onRemove={() => removeTask(task.id)}
          />
        ) : (
          <TaskCard key={task.id} taskId={task.id} filename={task.filename} />
        ),
      )}
    </div>
  );
}
