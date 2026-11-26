"use client";

import { useCallback, useEffect, useState } from "react";
import RiskGauge from "../../components/RiskGauge";
import ControlPanel from "../../components/ControlPanel";
import FactorBreakdown from "../../components/FactorBreakdown";
import EventTimeline from "../../components/EventTimeline";
import EventSummaryCard from "../../components/EventSummaryCard";
import RecommendationPanel from "../../components/RecommendationPanel";
import FuelEconomyBadge from "../../components/FuelEconomyBadge";
import TrendChart from "../../components/TrendChart";
import {
  getDrivers,
  getDriverTrips,
  getRuntimeInfo,
  getTripEvents,
  postCoach,
  postExplain,
  postScore,
} from "../../lib/api";
import { EMPTY_BEHAVIORS } from "../../lib/constants";

export default function DashboardPage() {
  const [drivers, setDrivers] = useState([]);
  const [selectedDriverId, setSelectedDriverId] = useState(null);
  // Slider positions: 0-1 behavior intensity per factor. Seeded from the
  // selected driver's real telematics (baseline_behaviors) each time the
  // driver changes; the user then drags to explore what-if scenarios.
  const [behaviors, setBehaviors] = useState(EMPTY_BEHAVIORS);
  const [baselineBehaviors, setBaselineBehaviors] = useState(EMPTY_BEHAVIORS);

  const [trips, setTrips] = useState([]);
  const [selectedTripId, setSelectedTripId] = useState(null);
  const [events, setEvents] = useState([]);
  const [eventsLoading, setEventsLoading] = useState(false);

  const [score, setScore] = useState(null);
  const [explain, setExplain] = useState(null);
  const [coach, setCoach] = useState(null);
  const [scoreLoading, setScoreLoading] = useState(false);
  const [coachLoading, setCoachLoading] = useState(false);

  const [runtimeInfo, setRuntimeInfo] = useState(null);
  const [error, setError] = useState(null);

  // initial load: drivers + runtime badge
  useEffect(() => {
    getDrivers()
      .then((list) => {
        setDrivers(list);
        if (list.length > 0) setSelectedDriverId(list[0].driver_id);
      })
      .catch((e) => setError(e.message));
    getRuntimeInfo()
      .then(setRuntimeInfo)
      .catch(() => {});
  }, []);

  // driver changed: load trips + explain (weight-independent)
  useEffect(() => {
    if (!selectedDriverId) return;
    setExplain(null);
    getDriverTrips(selectedDriverId)
      .then((list) => {
        setTrips(list);
        if (list.length > 0) setSelectedTripId(list[0].trip_id);
      })
      .catch((e) => setError(e.message));
    postExplain(selectedDriverId)
      .then(setExplain)
      .catch((e) => setError(e.message));
  }, [selectedDriverId]);

  // trip selection changed: load its event timeline
  useEffect(() => {
    if (!selectedTripId) return;
    setEventsLoading(true);
    getTripEvents(selectedTripId)
      .then(setEvents)
      .catch((e) => setError(e.message))
      .finally(() => setEventsLoading(false));
  }, [selectedTripId]);

  // driver changed: seed sliders from the driver's real telematics (baseline),
  // (re)compute the score at that baseline, and refresh coaching. Coaching is
  // grounded in the driver's real data, so it only refetches here -- not on
  // slider drags.
  useEffect(() => {
    if (!selectedDriverId) return;
    setScoreLoading(true);
    setCoachLoading(true);
    postScore(selectedDriverId, null)
      .then((resp) => {
        setScore(resp);
        setBaselineBehaviors(resp.baseline_behaviors);
        setBehaviors(resp.baseline_behaviors);
      })
      .catch((e) => setError(e.message))
      .finally(() => setScoreLoading(false));
    postCoach(selectedDriverId)
      .then(setCoach)
      .catch((e) => setError(e.message))
      .finally(() => setCoachLoading(false));
  }, [selectedDriverId]);

  // slider dragged: apply the what-if behaviors and recompute the score only
  // (coaching stays anchored to the driver's real baseline).
  const handleBehaviorsChange = useCallback(
    (next) => {
      setBehaviors(next);
      if (!selectedDriverId) return;
      setScoreLoading(true);
      postScore(selectedDriverId, next)
        .then(setScore)
        .catch((e) => setError(e.message))
        .finally(() => setScoreLoading(false));
    },
    [selectedDriverId]
  );

  return (
    <main className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-8">
      <header className="flex flex-wrap items-center justify-between gap-4 mb-8">
        <div>
          <h1 className="font-display text-2xl sm:text-3xl font-bold text-slate-100 tracking-wide">
            DRIVE<span className="text-teal-400">WISE</span> AI
          </h1>
          <p className="text-xs text-slate-500 mt-1">Driving Behavior Explainer</p>
        </div>

        <div className="flex items-center gap-3">
          {runtimeInfo && (
            <span className="text-[11px] uppercase tracking-wide px-2.5 py-1 rounded-full border border-asphalt-600 text-slate-400 readout">
              Engine: {runtimeInfo.gpu_active ? "GPU" : "CPU"} · {runtimeInfo.dataframe_backend}
            </span>
          )}
          <select
            value={selectedDriverId || ""}
            onChange={(e) => setSelectedDriverId(e.target.value)}
            className="bg-asphalt-800 border border-asphalt-600 rounded-md px-3 py-2 text-sm text-slate-200 focus-visible:outline-teal-400"
            aria-label="Select driver"
          >
            {drivers.map((d) => (
              <option key={d.driver_id} value={d.driver_id}>
                {d.driver_id} ({d.trip_count} trips)
              </option>
            ))}
          </select>
        </div>
      </header>

      {error && (
        <div className="mb-6 rounded-lg border border-danger-600/50 bg-danger-500/10 px-4 py-3 text-sm text-danger-300">
          {error}
        </div>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6 mb-6">
        <div className="lg:col-span-1">
          <RiskGauge
            weightedScore={score?.weighted_score ?? 0}
            mlPredictedRisk={score?.ml_predicted_risk ?? null}
          />
        </div>
        <div className="lg:col-span-2">
          <ControlPanel
            behaviors={behaviors}
            baseline={baselineBehaviors}
            onChange={handleBehaviorsChange}
          />
        </div>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-4 gap-6 mb-6">
        <FactorBreakdown
          contributions={explain?.contributions ?? []}
          weightedContributions={score?.weighted_contributions ?? []}
        />
        <EventSummaryCard eventSummary={score?.event_summary ?? {}} />
        <FuelEconomyBadge fuelEconomy={score?.fuel_economy_l_per_100km ?? null} />
        <TrendChart trips={trips} />
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6 mb-6">
        <div>
          <div className="flex items-center justify-between mb-2">
            <span className="text-xs text-slate-500">Viewing trip:</span>
            <select
              value={selectedTripId || ""}
              onChange={(e) => setSelectedTripId(e.target.value)}
              className="bg-asphalt-800 border border-asphalt-600 rounded-md px-2 py-1 text-xs text-slate-200 focus-visible:outline-teal-400"
              aria-label="Select trip"
            >
              {trips.map((t) => (
                <option key={t.trip_id} value={t.trip_id}>
                  {new Date(t.trip_date).toLocaleDateString()} · {t.distance_km.toFixed(1)} km
                </option>
              ))}
            </select>
          </div>
          <EventTimeline events={events} loading={eventsLoading} />
        </div>

        <RecommendationPanel coach={coach} loading={coachLoading} />
      </div>

      {scoreLoading && <p className="text-center text-xs text-slate-600">Updating score…</p>}
    </main>
  );
}
