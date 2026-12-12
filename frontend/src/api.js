// The only place the frontend talks to the backend.
export const API_URL = (import.meta.env.VITE_API_URL || "http://localhost:8000").replace(/\/$/, "");

async function parse(res) {
  if (!res.ok) {
    let detail = `${res.status} ${res.statusText}`;
    try {
      const body = await res.json();
      if (body.detail) detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
    } catch {
      /* not JSON */
    }
    throw new Error(detail);
  }
  return res.json();
}

const request = (path, options = {}) =>
  fetch(`${API_URL}${path}`, { headers: { "Content-Type": "application/json" }, ...options }).then(parse);

export const getHealth = () => request("/health");
export const getSamples = () => request("/samples");
export const getBenchmarks = () => request("/benchmarks");
export const getBenchmark = (id) => request(`/benchmarks/${encodeURIComponent(id)}`);
export const startJob = (payload) => request("/compare/jobs", { method: "POST", body: JSON.stringify(payload) });
export const getJob = (id) => request(`/compare/jobs/${id}`);
export const rerank = (reports, priorities) =>
  request("/compare/recommend", { method: "POST", body: JSON.stringify({ reports, priorities }) });

export const deploy = (payload) => request("/deployments", { method: "POST", body: JSON.stringify(payload) });
export const ask = (id, question) =>
  request(`/deployments/${id}/ask`, { method: "POST", body: JSON.stringify({ question }) });
export const markdownReport = (result) =>
  fetch(`${API_URL}/reports/markdown`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(result),
  }).then(async (res) => {
    if (!res.ok) throw new Error(`${res.status} ${res.statusText}`);
    return res.text();
  });

export function parseFile(file) {
  const form = new FormData();
  form.append("file", file);
  return fetch(`${API_URL}/documents/parse`, { method: "POST", body: form }).then(parse);
}

/** Start a comparison job and poll until it finishes. onProgress gets the job's progress object. */
export async function runJob(payload, onProgress, { intervalMs = 1000, signal } = {}) {
  let job = await startJob(payload);
  while (job.status === "queued" || job.status === "running") {
    if (signal?.aborted) throw new Error("Cancelled");
    onProgress?.(job.progress);
    await new Promise((r) => setTimeout(r, intervalMs));
    job = await getJob(job.id);
  }
  if (job.status === "error") throw new Error(job.error || "The comparison failed.");
  return job.result;
}
