-- Add papers.extraction_report, where a run records what it failed to import.
--
-- Without it there is no way to tell an import that stored everything from one
-- that dropped a table call and half a text batch: both leave a paper row, both
-- exit 0.  The column holds the losing units (evidence path + reason) and the
-- paper's `status` becomes 'partial' whenever it is non-empty.
--
-- Safe to run more than once.  Run it once per database created before this
-- column existed:
--
--     psql "$DATABASE_URL" -f migrate_extraction_report.sql
--
-- (or spell the connection string out: postgresql://<user>:<password>@<host>:5432/<db>)
--
-- extract_pipeline.py --write-db checks for the column up front and refuses to
-- import (before spending any API call) while it is still missing.  Papers
-- imported before the migration keep `extraction_report = NULL`, which means
-- "not recorded", not "complete" -- run check_completeness.py to see which of
-- them are in fact missing rows.

BEGIN;

ALTER TABLE papers ADD COLUMN IF NOT EXISTS extraction_report JSONB;

COMMIT;
