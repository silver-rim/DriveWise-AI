"use client";

import { EVENT_META } from "../lib/constants";

/**
 * Counts per event type as small chips/bars -- driver-level aggregate across
 * recent trips, from ScoreResponse.event_summary.
 */
export default function EventSummaryCard({ eventSummary = {} }) {
  const entries = Object.entries(eventSummary).sort((a, b) => b[1] - a[1]);
  const max = Math.max(...entries.map(([, count]) => count), 1);

  return (
    <div className="panel p-5">
      <h2 className="font-display text-sm uppercase tracking-widest text-teal-400 mb-1">Event Summary</h2>
      <p className="text-xs text-slate-500 mb-4">Across recent trips</p>

      {entries.length === 0 && <p className="text-sm text-slate-500">No events in recent trips.</p>}

      <div className="space-y-2.5">
        {entries.map(([type, count]) => {
          const meta = EVENT_META[type] || { label: type, icon: "•" };
          return (
            <div key={type} className="flex items-center gap-3">
              <span className="text-amber-400 w-4 text-center" aria-hidden="true">
                {meta.icon}
              </span>
              <span className="text-xs text-slate-300 w-36 truncate">{meta.label}</span>
              <div className="flex-1 h-2 rounded bg-asphalt-700 overflow-hidden">
                <div
                  className="h-full bg-teal-500/80 rounded transition-all duration-500"
                  style={{ width: `${(count / max) * 100}%` }}
                />
              </div>
              <span className="readout text-xs text-slate-400 w-6 text-right">{count}</span>
            </div>
          );
        })}
      </div>
    </div>
  );
}
