-- Chat thread keys are now namespaced by user (`u1:paper:4`). Legacy rows
-- were written before multi-tenancy under `paper:4` / `multi`; prefix them so
-- the new history loader finds the conversation instead of starting empty.
UPDATE chat_messages
   SET thread_key = 'u1:' || thread_key
 WHERE user_id = 1
   AND thread_key !~ '^u[0-9]+:';
