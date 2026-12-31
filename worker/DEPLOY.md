# Deploying the HarnessDrift Shared Drift Index (Cloudflare Worker + D1)

This Worker runs on Cloudflare's free tier (100,000 requests/day, D1 5M reads/day, 100k writes/day) and stores **only** anonymized aggregate fingerprints.

## Prerequisites
- Node.js 20+ and `wrangler` (`npm install -g wrangler`)
- Authenticated Cloudflare account (`wrangler login`)

## Exact Deployment Steps (Run Only When Approved)

1. Create the D1 database:
   ```bash
   cd worker
   wrangler d1 create harnessdrift-index-db
   ```
2. Copy the returned `database_id` into `worker/wrangler.toml` (replace `REPLACE_WITH_D1_DATABASE_ID`).
3. Apply the schema to D1:
   ```bash
   wrangler d1 execute harnessdrift-index-db --remote --file=./schema.sql
   ```
4. Deploy the Worker:
   ```bash
   wrangler deploy
   ```
5. Verify health:
   ```bash
   curl -s https://harnessdrift-index.<your-subdomain>.workers.dev/v1/health
   ```
6. (Optional) Seed demo data from the 300 public Open-SWE-Traces (clearly labeled `demo: true`):
   ```bash
   python3 worker/seed_demo.py --endpoint https://harnessdrift-index.<your-subdomain>.workers.dev
   ```

## Privacy & Poisoning Protections Built In
- **Strict allowlist**: rejects any payload containing prompts, code, paths, repo names, or session IDs.
- **k-anonymity (`K_ANONYMITY = 5`)**: cells with fewer than 5 distinct `install_id` contributors return `suppressed_k_anonymity` with zero metrics leaked.
- **Per-contributor deduplication & daily cap**: `UNIQUE(install_id, harness, harness_version, model, week_bucket)` plus a 20-cell/day cap per `install_id`.
- **Robust trimmed median (`TRIM_FRACTION = 0.10`)**: trims the top and bottom 10% of contributor values per metric to resist outlier poisoning.
