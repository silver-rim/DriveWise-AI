"use client";

import { EVENT_META } from "../lib/constants";

function formatTimestamp(sec) {
  const m = Math.floor(sec / 60);
  const s = Math.round(sec % 60);
  return `${m}:${s.toString().padStart(2, "0")}`;
}

/**
 * Scrollable per-trip timeline: icon + label + timestamp/km-marker for each
 * detected event, ordered chronologically.
 */
export default function EventTimeline({ events = [], loading = false }) {
  return (
    <div className="panel p-5">
      <h2 className="font-display text-sm uppercase tracking-widest text-teal-400 mb-4">Event Timeline</h2>

      {loading && <p className="text-sm text-slate-500">Loading events…</p>}

      {!loading && events.length === 0 && (
        <p className="text-sm text-slate-500">No events recorded for this trip.</p>
      )}

      {!loading && events.length > 0 && (
        <ol className="max-h-72 overflow-y-auto space-y-2 pr-1">
          {events.map((e, i) => {
            const meta = EVENT_META[e.event_type] || { label: e.event_type, icon: "•" };
            return (
              <li
                key={`${e.event_type}-${e.timestamp_offset_sec}-${i}`}
                className="flex items-center gap-3 rounded-lg border border-asphalt-700 bg-asphalt-800/60 px-3 py-2"
              >
                <span className="text-amber-400 text-base leading-none" aria-hidden="true">
                  {meta.icon}
                </span>
                <div className="flex-1 min-w-0">
                  <div className="text-sm text-slate-200 truncate">{meta.label}</div>
                  <div className="readout text-[11px] text-slate-500">
                    {formatTimestamp(e.timestamp_offset_sec)} · {e.distance_marker_km.toFixed(2)} km
                  </div>
                </div>
                <div className="readout text-xs text-slate-400">sev {e.severity.toFixed(2)}</div>
              </li>
            );
          })}
        </ol>
      )}
    </div>
  );
}
