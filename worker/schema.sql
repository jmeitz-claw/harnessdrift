-- HarnessDrift Shared Drift Index (Cloudflare D1 / SQLite compatible)
CREATE TABLE IF NOT EXISTS submissions (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  install_id TEXT NOT NULL,
  harness TEXT NOT NULL,
  harness_version TEXT NOT NULL,
  model TEXT NOT NULL,
  week_bucket TEXT NOT NULL,
  session_count INTEGER NOT NULL,
  metrics_json TEXT NOT NULL,
  tool_mix_json TEXT NOT NULL,
  is_demo INTEGER NOT NULL DEFAULT 0,
  updated_at TEXT NOT NULL,
  UNIQUE(install_id, harness, harness_version, model, week_bucket)
);

CREATE INDEX IF NOT EXISTS idx_submissions_cell
  ON submissions(harness, harness_version, model, week_bucket);

CREATE TABLE IF NOT EXISTS rate_limits (
  install_id TEXT NOT NULL,
  utc_day TEXT NOT NULL,
  count INTEGER NOT NULL DEFAULT 0,
  PRIMARY KEY (install_id, utc_day)
);
