const BASE_URL = process.env.NEXT_PUBLIC_API_BASE_URL || "http://localhost:8000";

async function request(path, options = {}) {
  const res = await fetch(`${BASE_URL}${path}`, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  if (!res.ok) {
    const body = await res.text().catch(() => "");
    throw new Error(`API ${path} failed: ${res.status} ${body}`);
  }
  return res.json();
}

export function getDrivers() {
  return request("/api/drivers");
}

export function getDriverTrips(driverId) {
  return request(`/api/drivers/${encodeURIComponent(driverId)}/trips`);
}

export function getTripEvents(tripId) {
  return request(`/api/trips/${encodeURIComponent(tripId)}/events`);
}

// behaviors: optional { factor: 0-1 } what-if overrides. Omit (null) to score
// the driver exactly as their real telematics read.
export function postScore(driverId, behaviors) {
  return request("/api/score", {
    method: "POST",
    body: JSON.stringify({ driver_id: driverId, behaviors: behaviors ?? null }),
  });
}

export function postExplain(driverId) {
  return request("/api/explain", {
    method: "POST",
    body: JSON.stringify({ driver_id: driverId }),
  });
}

export function postRecommendations(driverId) {
  return request("/api/recommendations", {
    method: "POST",
    body: JSON.stringify({ driver_id: driverId }),
  });
}

export function postCoach(driverId) {
  return request("/api/coach", {
    method: "POST",
    body: JSON.stringify({ driver_id: driverId }),
  });
}

export function getRuntimeInfo() {
  return request("/api/runtime-info");
}
