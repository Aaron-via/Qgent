-- Cooperative cancellation for an ingest task.
--
-- The API sets this flag on a running task; the worker's stage watcher sees
-- it, kills the parse/extract child process tree, deletes the uploaded
-- artefacts and removes the task row. A queued task is deleted outright by
-- the API, so no worker ever sees it.
ALTER TABLE tasks
    ADD COLUMN IF NOT EXISTS cancel_requested BOOLEAN NOT NULL DEFAULT FALSE;
