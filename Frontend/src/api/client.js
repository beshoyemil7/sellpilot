export const BASE = import.meta.env.VITE_API_URL || "http://localhost:8000";

export async function api(path, options) {
  try {
    const res = await fetch(BASE + path, { headers: { "Content-Type": "application/json" }, ...options });
    const body = await res.json().catch(() => null);
    if (res.ok) return { data: body, demo: false, error: null };
    const detail = typeof body?.detail === "string" ? body.detail : JSON.stringify(body?.detail ?? "");
    return { data: null, demo: false, error: detail || `Request failed (${res.status})` };
  } catch (e) {
    return { data: null, demo: false, error: `Cannot reach the backend at ${BASE}. Start it, then reload.` };
  }
}
