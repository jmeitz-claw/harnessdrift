/**
 * HarnessDrift Shared Drift Index -- Cloudflare Worker + D1
 *
 * Security & privacy properties:
 * - Strict allowlist validation (rejects prompts, code, paths, repo names, task text)
 * - k-anonymity threshold (default k=5 distinct install_ids) before returning any cell
 * - Per-contributor deduplication (UNIQUE install_id per cell) + daily rate limit
 * - Poisoning resistance via trimmed robust median (default 10% trim on each tail)
 * - Clearly labels demo vs live contributors
 */

const ALLOWED_TOP_KEYS = new Set(["schema_version", "install_id", "demo", "cells"]);
const ALLOWED_CELL_KEYS = new Set([
  "harness", "harness_version", "model", "week_bucket", "session_count", "metrics", "tool_mix",
]);
const ALLOWED_METRIC_KEYS = [
  "steps",
  "tool_calls",
  "edit_read_ratio",
  "error_retry_rate",
  "refusal_rate",
  "permission_prompt_rate",
  "total_tokens",
  "cache_hit_share",
  "mean_latency_ms",
  "test_run_rate",
  "unverified_done_claim",
];
const ALLOWED_METRIC_SET = new Set(ALLOWED_METRIC_KEYS);
const ALLOWED_TOOL_MIX_KEYS = ["read", "edit", "exec", "search", "test", "other"];
const ALLOWED_TOOL_MIX_SET = new Set(ALLOWED_TOOL_MIX_KEYS);
const WEEK_RE = /^\d{4}-W\d{2}$/;
const INSTALL_ID_RE = /^[a-f0-9]{16,64}$/;
const SAFE_LABEL_RE = /^[A-Za-z0-9._:@/+ -]{1,80}$/;

function jsonResponse(obj, status = 200) {
  return new Response(JSON.stringify(obj), {
    status,
    headers: { "Content-Type": "application/json; charset=utf-8" },
  });
}

function validatePayload(body) {
  if (!body || typeof body !== "object" || Array.isArray(body)) {
    return "Payload must be a JSON object";
  }
  for (const k of Object.keys(body)) {
    if (!ALLOWED_TOP_KEYS.has(k)) return `Disallowed key: ${k}`;
  }
  if (body.schema_version !== 1) return "Unsupported schema_version";
  if (typeof body.install_id !== "string" || !INSTALL_ID_RE.test(body.install_id)) {
    return "Invalid install_id";
  }
  if (!Array.isArray(body.cells) || body.cells.length === 0 || body.cells.length > 50) {
    return "cells must be a non-empty list of at most 50 entries";
  }
  for (const cell of body.cells) {
    if (!cell || typeof cell !== "object" || Array.isArray(cell)) return "Invalid cell object";
    for (const k of Object.keys(cell)) {
      if (!ALLOWED_CELL_KEYS.has(k)) return `Disallowed cell key: ${k}`;
    }
    for (const f of ["harness", "harness_version", "model"]) {
      const v = cell[f];
      if (typeof v !== "string" || !SAFE_LABEL_RE.test(v) || v.startsWith("/") || v.includes("\\")) {
        return `Invalid ${f}`;
      }
    }
    if (typeof cell.week_bucket !== "string" || !WEEK_RE.test(cell.week_bucket)) {
      return "Invalid week_bucket";
    }
    if (!Number.isInteger(cell.session_count) || cell.session_count < 1 || cell.session_count > 100000) {
      return "Invalid session_count";
    }
    if (!cell.metrics || typeof cell.metrics !== "object") return "Invalid metrics";
    for (const [k, v] of Object.entries(cell.metrics)) {
      if (!ALLOWED_METRIC_SET.has(k) || typeof v !== "number" || !Number.isFinite(v)) {
        return `Invalid metric: ${k}`;
      }
    }
    if (!cell.tool_mix || typeof cell.tool_mix !== "object") return "Invalid tool_mix";
    for (const [k, v] of Object.entries(cell.tool_mix)) {
      if (!ALLOWED_TOOL_MIX_SET.has(k) || typeof v !== "number" || !Number.isFinite(v) || v < 0 || v > 1) {
        return `Invalid tool_mix: ${k}`;
      }
    }
  }
  return null;
}

function trimmedMedianAndIqr(values, trimFraction = 0.10) {
  const nums = values.filter((v) => typeof v === "number" && Number.isFinite(v)).sort((a, b) => a - b);
  if (nums.length === 0) return { median: 0, iqr: 0 };
  const trim = Math.floor(nums.length * trimFraction);
  const sliced = nums.length > 2 * trim ? nums.slice(trim, nums.length - trim) : nums;
  const mid = Math.floor(sliced.length / 2);
  const med = sliced.length % 2 === 1 ? sliced[mid] : (sliced[mid - 1] + sliced[mid]) / 2;
  const q1 = sliced[Math.floor(sliced.length * 0.25)];
  const q3 = sliced[Math.min(sliced.length - 1, Math.floor(sliced.length * 0.75))];
  return { median: Math.round(med * 10000) / 10000, iqr: Math.round((q3 - q1) * 10000) / 10000 };
}

const LANDING_HTML = `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>HarnessDrift Shared Drift Index</title>
<style>
  body { font-family: system-ui, -apple-system, "Segoe UI", sans-serif; max-width: 760px; margin: 2.5rem auto; padding: 0 1.25rem; line-height: 1.55; color: #1d1d1f; background: #fff; }
  h1 { font-size: 1.7rem; margin-bottom: 0.25rem; }
  h2 { font-size: 1.15rem; margin-top: 2rem; }
  code { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.92em; background: #f2f2f4; padding: 0.1em 0.35em; border-radius: 4px; }
  table { border-collapse: collapse; width: 100%; }
  th, td { text-align: left; vertical-align: top; padding: 0.45rem 0.6rem; border-bottom: 1px solid #e3e3e6; }
  .muted { color: #555; }
  @media (prefers-color-scheme: dark) { body { background: #111; color: #eee; } code { background: #222; } th, td { border-color: #333; } .muted { color: #aaa; } }
</style>
</head>
<body>
<h1>HarnessDrift Shared Drift Index</h1>
<p class="muted">An opt-in, anonymized index that lets HarnessDrift users compare their coding agent's behavior with everyone else's, to answer "is it me or everyone?".</p>
<p>HarnessDrift is a local-first tool that detects and attributes behavioral drift in coding-agent session logs. The index stores only anonymized aggregate fingerprints: harness, harness version, model, ISO week, session count, and metric medians. It never accepts prompts, code, paths, repository names, or task text, and uploads happen only when a user runs <code>harnessdrift share --yes</code>.</p>
<p>Results are returned only for groups with at least 5 distinct contributors (k-anonymity), and each metric uses a median with the top and bottom 10% trimmed to limit the effect of outliers.</p>

<h2>API endpoints</h2>
<table>
<tr><th>Endpoint</th><th>What it does</th></tr>
<tr><td><code>GET /v1/health</code></td><td>Health check. Returns <code>{"status":"ok"}</code> with the k-anonymity and trim settings.</td></tr>
<tr><td><code>GET /v1/world</code></td><td>Aggregate medians for a group. Query parameters: <code>harness</code>, <code>harness_version</code>, <code>model</code>, optional <code>week_bucket</code> (for example <code>2026-W52</code>) and <code>include_demo=0</code> to exclude demo data. Groups below 5 contributors return <code>suppressed_k_anonymity</code>.</td></tr>
<tr><td><code>POST /v1/share</code></td><td>Submit an anonymized aggregate payload (JSON, schema version 1). Unknown keys are rejected, and each install is capped per day.</td></tr>
</table>
<p>Example: <a href="/v1/health">/v1/health</a></p>

<h2>Links</h2>
<ul>
<li>Source and free Lite edition: <a href="https://github.com/jmeitz-claw/harnessdrift">github.com/jmeitz-claw/harnessdrift</a></li>
<li>PyPI: <a href="https://pypi.org/project/harnessdrift/">pip install harnessdrift</a></li>
<li>HarnessDrift Pro: <a href="https://meitzcraft7.gumroad.com/l/fwdmgs">Gumroad</a></li>
</ul>
</body>
</html>
`;

function landingResponse() {
  return new Response(LANDING_HTML, {
    status: 200,
    headers: { "Content-Type": "text/html; charset=utf-8", "Cache-Control": "public, max-age=300" },
  });
}

export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    const kMin = parseInt(env.K_ANONYMITY || "5", 10);
    const maxPerDay = parseInt(env.MAX_SUBMISSIONS_PER_INSTALL_PER_DAY || "20", 10);
    const trimFrac = parseFloat(env.TRIM_FRACTION || "0.10");

    if ((request.method === "GET" || request.method === "HEAD") && (url.pathname === "/" || url.pathname === "/index.html")) {
      return landingResponse();
    }

    if (request.method === "GET" && url.pathname === "/v1/health") {
      return jsonResponse({ status: "ok", k_anonymity: kMin, trim_fraction: trimFrac });
    }

    if (request.method === "POST" && url.pathname === "/v1/share") {
      let body;
      try {
        body = await request.json();
      } catch {
        return jsonResponse({ error: "Invalid JSON" }, 400);
      }
      const err = validatePayload(body);
      if (err) return jsonResponse({ error: err }, 400);

      const utcDay = new Date().toISOString().slice(0, 10);
      const existing = await env.DB.prepare(
        "SELECT count FROM rate_limits WHERE install_id = ? AND utc_day = ?"
      ).bind(body.install_id, utcDay).first();
      const currentCount = existing ? existing.count : 0;
      if (currentCount + body.cells.length > maxPerDay) {
        return jsonResponse({ error: "Daily submission cap exceeded for this install_id" }, 429);
      }

      const now = new Date().toISOString();
      const isDemo = body.demo ? 1 : 0;
      for (const cell of body.cells) {
        await env.DB.prepare(
          `INSERT INTO submissions
            (install_id, harness, harness_version, model, week_bucket, session_count, metrics_json, tool_mix_json, is_demo, updated_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
           ON CONFLICT(install_id, harness, harness_version, model, week_bucket)
           DO UPDATE SET session_count = excluded.session_count, metrics_json = excluded.metrics_json,
                         tool_mix_json = excluded.tool_mix_json, is_demo = excluded.is_demo, updated_at = excluded.updated_at`
        ).bind(
          body.install_id, cell.harness, cell.harness_version, cell.model, cell.week_bucket,
          cell.session_count, JSON.stringify(cell.metrics), JSON.stringify(cell.tool_mix), isDemo, now
        ).run();
      }
      await env.DB.prepare(
        `INSERT INTO rate_limits (install_id, utc_day, count) VALUES (?, ?, ?)
         ON CONFLICT(install_id, utc_day) DO UPDATE SET count = count + excluded.count`
      ).bind(body.install_id, utcDay, body.cells.length).run();

      return jsonResponse({ status: "accepted", cells_stored: body.cells.length, demo: Boolean(isDemo) });
    }

    if (request.method === "GET" && url.pathname === "/v1/world") {
      const harness = url.searchParams.get("harness") || "";
      const harnessVersion = url.searchParams.get("harness_version") || "";
      const model = url.searchParams.get("model") || "";
      const weekBucket = url.searchParams.get("week_bucket") || "";
      const includeDemo = url.searchParams.get("include_demo") !== "0";

      let sql = "SELECT install_id, session_count, metrics_json, tool_mix_json, is_demo FROM submissions WHERE harness = ? AND harness_version = ? AND model = ?";
      const binds = [harness, harnessVersion, model];
      if (weekBucket) {
        sql += " AND week_bucket = ?";
        binds.push(weekBucket);
      }
      if (!includeDemo) {
        sql += " AND is_demo = 0";
      }
      const res = await env.DB.prepare(sql).bind(...binds).all();
      const rows = res.results || [];
      const distinctContributors = new Set(rows.map((r) => r.install_id)).size;

      if (distinctContributors < kMin) {
        return jsonResponse({
          status: "suppressed_k_anonymity",
          contributors: distinctContributors,
          k_required: kMin,
          message: `Cell has ${distinctContributors} contributors (requires at least ${kMin} for k-anonymity).`,
        });
      }

      const demoContributors = new Set(rows.filter((r) => r.is_demo === 1).map((r) => r.install_id)).size;
      const liveContributors = new Set(rows.filter((r) => r.is_demo === 0).map((r) => r.install_id)).size;
      const totalSessions = rows.reduce((acc, r) => acc + (r.session_count || 0), 0);

      const metricsOut = {};
      const iqrOut = {};
      for (const k of ALLOWED_METRIC_KEYS) {
        const vals = rows.map((r) => JSON.parse(r.metrics_json)[k]);
        const stats = trimmedMedianAndIqr(vals, trimFrac);
        metricsOut[k] = stats.median;
        iqrOut[k] = stats.iqr;
      }
      const toolMixOut = {};
      for (const k of ALLOWED_TOOL_MIX_KEYS) {
        const vals = rows.map((r) => JSON.parse(r.tool_mix_json)[k]);
        toolMixOut[k] = trimmedMedianAndIqr(vals, trimFrac).median;
      }

      return jsonResponse({
        status: "ok",
        harness,
        harness_version: harnessVersion,
        model,
        week_bucket: weekBucket || "all",
        contributors: distinctContributors,
        live_contributors: liveContributors,
        demo_contributors: demoContributors,
        total_sessions: totalSessions,
        k_required: kMin,
        trim_fraction: trimFrac,
        metrics: metricsOut,
        iqr: iqrOut,
        tool_mix: toolMixOut,
      });
    }

    return jsonResponse({ error: "Not found" }, 404);
  },
};
