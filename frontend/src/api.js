// The only place the frontend talks to the backend.
export const API_URL = (import.meta.env.VITE_API_URL || "http://localhost:8000").replace(/\/$/, "");

async function request(path, options = {}) {
  const res = await fetch(`${API_URL}${path}`, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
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

export const getHealth = () => request("/health");
export const getSamples = () => request("/samples");
export const runComparison = (payload) => request("/compare/run", { method: "POST", body: JSON.stringify(payload) });
export const rerank = (reports, priorities) =>
  request("/compare/recommend", { method: "POST", body: JSON.stringify({ reports, priorities }) });
