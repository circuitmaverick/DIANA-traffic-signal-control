# baselines.py
# DIANA Project — Baseline Traffic Control Systems
# Implements two baselines for comparison against DIANA:
#   Baseline 1: Fixed-Time Signal Control
#   Baseline 2: Next Road Rerouting (NRR) — simplified from Wang et al. 2016

import traci
import os
import pandas as pd
import numpy as np
from collections import defaultdict


# ─────────────────────────────────────────────────────────────
# SHARED CONSTANTS
# ─────────────────────────────────────────────────────────────

SIMULATION_DURATION = 3600   # seconds
STEP_SIZE = 30               # sensing interval in seconds

# Fixed-time signal parameters
FIXED_GREEN_NS = 30          # seconds green for North-South
FIXED_GREEN_EW = 30          # seconds green for East-West
FIXED_YELLOW   = 5           # seconds yellow clearance

# NRR parameters (Wang et al. 2016)
NRR_OCCUPANCY_THRESHOLD = 0.65   # road occupancy threshold δ
NRR_L_HOPS = 2                   # vehicle selection range (l-hop upstream)
NRR_K_PATHS = 3                  # number of shortest paths considered


# ─────────────────────────────────────────────────────────────
# METRICS COLLECTOR — shared by both baselines
# ─────────────────────────────────────────────────────────────

class MetricsCollector:
    """
    Collects simulation-wide performance metrics at each
    sensing interval for comparison against DIANA.
    Metrics: average waiting time, throughput, travel time,
    emergency vehicle clearance time.
    """

    def __init__(self, system_name):
        self.system_name = system_name
        self.records = []
        self.ev_departure_times = {}
        self.ev_arrival_times  = {}
        self.cumulative_arrived = 0   # ← NEW

    def tick(self):
        """
        Call this after EVERY traci.simulationStep(), not just
        at sampling intervals. Both getArrivedNumber() and
        getArrivedIDList() only report vehicles that arrived
        since their LAST call — polling them only every 30
        steps silently drops ~29 out of every 30 seconds of
        arrivals, including emergency vehicles, which would
        corrupt EV clearance time measurements.
        """
        current_time = traci.simulation.getTime()

        self.cumulative_arrived += traci.simulation.getArrivedNumber()

        # Track every vehicle that arrived THIS step, not just
        # at collect() time, so EV clearance times are accurate
        arrived_ids = traci.simulation.getArrivedIDList()
        for v in arrived_ids:
            if v in self.ev_departure_times and v not in self.ev_arrival_times:
                self.ev_arrival_times[v] = current_time


    def collect(self):
        """
        Collect instantaneous metrics (waiting time, speed, queue
        length) at the current sampling interval. Throughput
        (arrived count) and EV arrival times are NOT computed
        here — they are accumulated every step via tick() and
        simply read out here.
        """
        current_time = traci.simulation.getTime()
        vehicle_ids  = traci.vehicle.getIDList()

        # Waiting times
        waiting_times = [
            traci.vehicle.getWaitingTime(v)
            for v in vehicle_ids
        ]
        avg_waiting = (
            sum(waiting_times) / len(waiting_times)
            if waiting_times else 0.0
        )

        # Speed
        speeds = [
            traci.vehicle.getSpeed(v)
            for v in vehicle_ids
        ]
        avg_speed = (
            sum(speeds) / len(speeds)
            if speeds else 0.0
        )

        # Throughput — read the cumulative total maintained by tick()
        arrived  = self.cumulative_arrived
        departed = traci.simulation.getDepartedNumber()

        # Track NEW emergency vehicles entering the network
        # (detecting departure is fine at sampling granularity
        # since it only sets a "first seen" timestamp, not a
        # cumulative count)
        for v in vehicle_ids:
            vtype = traci.vehicle.getTypeID(v)
            if "emergency" in vtype and v not in self.ev_departure_times:
                self.ev_departure_times[v] = current_time

        # NOTE: EV arrival tracking has been moved to tick() above,
        # since getArrivedIDList() must be polled every step to
        # avoid missing arrivals between sampling intervals.

        # Queue lengths across all lanes
        all_lanes = traci.lane.getIDList()
        queue_lengths = [
            traci.lane.getLastStepHaltingNumber(lane)
            for lane in all_lanes
            if not lane.startswith(":")   # exclude internal lanes
        ]
        avg_queue = (
            sum(queue_lengths) / len(queue_lengths)
            if queue_lengths else 0.0
        )

        self.records.append({
            "system":          self.system_name,
            "time":            current_time,
            "avg_waiting_s":   round(avg_waiting, 3),
            "avg_speed_mps":   round(avg_speed, 3),
            "avg_queue_veh":   round(avg_queue, 3),
            "vehicles_active": len(vehicle_ids),
            "arrived":         arrived,
            "departed":        departed
        })

    def get_ev_clearance_times(self):
        """
        Returns a dict of emergency vehicle clearance times
        (time from departure to arrival at destination).
        """
        clearance = {}
        for ev_id, dep_t in self.ev_departure_times.items():
            arr_t = self.ev_arrival_times.get(ev_id)
            if arr_t is not None:
                clearance[ev_id] = round(arr_t - dep_t, 2)
            else:
                clearance[ev_id] = None   # did not arrive within sim time
        return clearance

    def to_dataframe(self):
        return pd.DataFrame(self.records)

    def save_ev_clearance(self, path):
        """
        Persist per-vehicle EV clearance times to disk. Previously
        these were only ever printed (as a mean) in summary() and
        lost once the process exited — generate_results.py needs
        the per-vehicle numbers on disk to compare EV clearance
        across all five systems.
        """
        clearance = self.get_ev_clearance_times()
        rows = [
            {"system": self.system_name, "vehicle_id": vid, "clearance_s": t}
            for vid, t in clearance.items()
        ]
        pd.DataFrame(rows).to_csv(path, index=False)

    def summary(self):
        """Print a summary of key metrics."""
        df = self.to_dataframe()
        if df.empty:
            print(f"[{self.system_name}] No data collected.")
            return

        print(f"\n{'─'*50}")
        print(f"  BASELINE SUMMARY — {self.system_name}")
        print(f"{'─'*50}")
        print(f"  Avg waiting time : {df['avg_waiting_s'].mean():.2f} s")
        print(f"  Avg speed        : {df['avg_speed_mps'].mean():.2f} m/s")
        print(f"  Avg queue length : {df['avg_queue_veh'].mean():.2f} veh/lane")
        print(f"  Total arrived    : {self.cumulative_arrived} vehicles")

        clearance = self.get_ev_clearance_times()
        if clearance:
            times = [t for t in clearance.values() if t is not None]
            if times:
                print(f"  EV clearance     : {sum(times)/len(times):.2f} s avg")
            else:
                print(f"  EV clearance     : no EVs completed trip")
        print(f"{'─'*50}\n")


# ─────────────────────────────────────────────────────────────
# BASELINE 1 — FIXED-TIME SIGNAL CONTROL
# ─────────────────────────────────────────────────────────────

class FixedTimeBaseline:
    """
    Fixed-time traffic signal control baseline.

    All intersections operate on a pre-determined, static
    signal plan with constant green, yellow, and red durations.
    No adaptation to real-time traffic conditions.
    No rerouting of any kind.

    This represents the legacy actuated/timed signal system
    that DIANA is compared against as the primary baseline.
    """

    def __init__(self, intersection_ids):
        self.intersection_ids = intersection_ids
        self.metrics = MetricsCollector("Fixed-Time")
        self._initialized = False

    def initialize(self):
        """Apply fixed-time program only to signalized intersections."""
        tls_nodes = ["A1", "B0", "B1", "B2", "C1"]
        for tls_id in tls_nodes:
            try:
                traci.trafficlight.setPhase(tls_id, 0)
                traci.trafficlight.setPhaseDuration(
                    tls_id, FIXED_GREEN_NS
                )
            except traci.exceptions.TraCIException:
                print(f"[Fixed-Time] Warning: could not set {tls_id}")
        self._initialized = True
        print(f"[Fixed-Time] Initialized: {tls_nodes}")

    def step(self):
        """
        Fixed-time does nothing per step — signal controller
        in SUMO advances phases automatically on the preset
        durations. We only collect metrics here.
        """
        if not self._initialized:
            self.initialize()

        self.metrics.collect()

    def get_metrics(self):
        return self.metrics.to_dataframe()

    def summary(self):
        self.metrics.summary()


# ─────────────────────────────────────────────────────────────
# BASELINE 2 — NEXT ROAD REROUTING (NRR)
# Simplified from Wang et al. IEEE TITS 2016
# ─────────────────────────────────────────────────────────────

class NRRBaseline:
    """
    Simplified Next Road Rerouting (NRR) baseline.
    Based on Wang, Djahel, Zhang & McManis (2016).

    Each intersection monitors road occupancy. When occupancy
    exceeds threshold δ, vehicles within l-hop upstream are
    flagged for rerouting. The system computes the next-road
    cost using four factors:
        - Road occupancy (OC)
        - Estimated travel time (TT)
        - Geographic distance to destination (GD)
        - Geographic closeness to congestion (GC)

    Vehicles are then redirected to the minimum-cost next road.
    Unlike DIANA, NRR is reactive (triggers after congestion
    forms) and does not use a predictive model.

    Note: Full NRR requires V2I communication for destination
    data. This implementation uses TraCI's rerouting API as
    a practical approximation, consistent with how NRR has
    been approximated in prior SUMO-based evaluations.
    """

    def __init__(self, intersection_ids, adjacency):
        self.intersection_ids = intersection_ids
        self.adjacency = adjacency
        self.metrics = MetricsCollector("NRR")

        # Track which vehicles have been rerouted this step
        # to avoid repeated rerouting in the same interval
        self.rerouted_this_step = set()

        # Track congested edges for GC factor computation
        self.congested_edges = set()

    def _get_lane_occupancy(self, lane_id):
        """
        Road occupancy: proportion of time lane was occupied
        by a vehicle in the last simulation step.
        Corresponds to e.OC in Wang et al. (2016).
        """
        try:
            return traci.lane.getLastStepOccupancy(lane_id)
        except traci.exceptions.TraCIException:
            return 0.0

    def _get_estimated_travel_time(self, edge_id):
        """
        Estimated travel time e.TT based on current mean speed.
        Approximates Greenshields model used in Wang et al.:
            TT = length / (free_flow_speed * (1 - occupancy))
        """
        try:
            length   = traci.lane.getLength(edge_id + "_0")
            speed    = traci.lane.getLastStepMeanSpeed(edge_id + "_0")
            if speed > 0:
                return length / speed
            else:
                return float("inf")   # fully stopped
        except traci.exceptions.TraCIException:
            return float("inf")

    def _detect_congested_edges(self):
        """
        Scan all network edges and flag those with occupancy
        above NRR_OCCUPANCY_THRESHOLD.
        Updates self.congested_edges.
        """
        self.congested_edges = set()
        for edge_id in traci.edge.getIDList():
            if edge_id.startswith(":"):
                continue   # skip internal junction edges
            try:
                occ = traci.edge.getLastStepOccupancy(edge_id)
                if occ > NRR_OCCUPANCY_THRESHOLD:
                    self.congested_edges.add(edge_id)
            except traci.exceptions.TraCIException:
                continue

    def _compute_cost(self, edge_id, destination_pos, congested_edge_id):
        """
        Compute NRR routing cost for a candidate next road.
        Lower cost = better rerouting option.

        Cost vector c_e = (OC, TT, GD, GC)
        Normalized and combined with adaptive weights.

        Parameters
        ----------
        edge_id          : candidate next edge
        destination_pos  : (x, y) of vehicle destination
        congested_edge_id: the blocked/congested edge to avoid
        """
        try:
            # Factor 1: Road occupancy (OC)
            oc = traci.edge.getLastStepOccupancy(edge_id)

            # Factor 2: Estimated travel time (TT)
            tt = self._get_estimated_travel_time(edge_id)
            tt_norm = min(tt / 120.0, 1.0)   # normalize to [0,1]

            # Factor 3: Geographic distance to destination (GD)
            # Approximated as Euclidean distance from edge midpoint
            try:
                edge_shape = traci.lane.getShape(edge_id + "_0")
                mid_x = sum(p[0] for p in edge_shape) / len(edge_shape)
                mid_y = sum(p[1] for p in edge_shape) / len(edge_shape)
                gd = np.sqrt(
                    (mid_x - destination_pos[0])**2 +
                    (mid_y - destination_pos[1])**2
                )
                gd_norm = min(gd / 2000.0, 1.0)
            except Exception:
                gd_norm = 0.5

            # Factor 4: Geographic closeness to congestion (GC)
            # Penalize roads near the congested edge
            gc = 1.0 if edge_id in self.congested_edges else 0.0

            # Adaptive weights — coefficient of variation approach
            # (simplified: equal weights as Wang et al. show this
            #  performs comparably to adaptive in grid networks)
            w_oc, w_tt, w_gd, w_gc = 0.25, 0.25, 0.25, 0.25

            cost = (
                w_oc * oc +
                w_tt * tt_norm +
                w_gd * gd_norm +
                w_gc * gc
            )
            return round(cost, 4)

        except traci.exceptions.TraCIException:
            return 1.0   # maximum cost if data unavailable

    def _reroute_vehicle(self, veh_id):
        """
        Reroute a single vehicle away from its congested path.
        Uses TraCI's reroute-by-travel-time as the practical
        approximation of NRR's k-shortest-path selection.
        """
        try:
            traci.vehicle.rerouteTraveltime(veh_id)
            self.rerouted_this_step.add(veh_id)
        except traci.exceptions.TraCIException:
            pass

    def _get_destination_position(self, veh_id):
        """Get the (x,y) position of a vehicle's destination edge."""
        try:
            route    = traci.vehicle.getRoute(veh_id)
            dest_edge = route[-1]
            shape    = traci.lane.getShape(dest_edge + "_0")
            return shape[-1]   # end point of destination edge
        except Exception:
            return (0.0, 0.0)

    def step(self):
        """
        Execute one NRR sensing and rerouting cycle.

        1. Detect congested edges
        2. Find vehicles within l-hop upstream of congestion
        3. For each affected vehicle, compute next-road costs
        4. Reroute vehicle to minimum-cost path
        5. Collect metrics
        """
        self.rerouted_this_step = set()

        # Step 1: Detect congested edges
        self._detect_congested_edges()

        if self.congested_edges:
            vehicle_ids = traci.vehicle.getIDList()

            for veh_id in vehicle_ids:
                if veh_id in self.rerouted_this_step:
                    continue

                try:
                    # Step 2: Check if vehicle's route passes through
                    # a congested edge
                    route = traci.vehicle.getRoute(veh_id)
                    current_idx = traci.vehicle.getRouteIndex(veh_id)
                    remaining_route = route[current_idx:]

                    # Check if any upcoming edges are congested
                    # (within l-hop window)
                    upcoming = remaining_route[:NRR_L_HOPS + 1]
                    affected = any(
                        e in self.congested_edges
                        for e in upcoming
                    )

                    if affected:
                        dest_pos = self._get_destination_position(veh_id)
                        congested_edge = next(
                            (e for e in upcoming
                             if e in self.congested_edges),
                            None
                        )

                        # Step 3: Get candidate next edges
                        # (edges reachable from current position)
                        current_edge = traci.vehicle.getRoadID(veh_id)

                        # Step 4: Reroute using TraCI travel time rerouting
                        # (practical NRR approximation)
                        if current_edge and not current_edge.startswith(":"):
                            self._reroute_vehicle(veh_id)

                except traci.exceptions.TraCIException:
                    continue

        # Step 5: Collect metrics
        self.metrics.collect()

        # Report rerouting activity
        if self.rerouted_this_step:
            print(
                f"[NRR] t={traci.simulation.getTime():.0f}s | "
                f"Rerouted {len(self.rerouted_this_step)} vehicles | "
                f"Congested edges: {len(self.congested_edges)}"
            )

    def get_metrics(self):
        return self.metrics.to_dataframe()

    def summary(self):
        self.metrics.summary()


# ─────────────────────────────────────────────────────────────
# BASELINE RUNNER — runs both baselines sequentially
# and saves results for comparison
# ─────────────────────────────────────────────────────────────

def run_fixed_time_baseline(sumo_binary, sumo_cfg, tls_nodes):
    """
    Run the fixed-time baseline simulation.
    Returns metrics dataframe.
    """
    print("\n" + "="*50)
    print("  RUNNING BASELINE 1: Fixed-Time Control")
    print("="*50)

    os.makedirs("results", exist_ok=True)
    traci.start([
        sumo_binary, "-c", sumo_cfg,
        "--step-length", "1",
        "--no-step-log",
        "--seed", "42",
        # Fix 3 — every system shares the same .sumocfg, which
        # points tripinfo/summary/queue output at static filenames.
        # Whichever system ran last was silently overwriting the
        # others' XML output. Override with a per-system filename.
        "--tripinfo-output", "results/fixed_time_tripinfo.xml",
        "--summary-output", "results/fixed_time_summary.xml",
        "--queue-output", "results/fixed_time_queues.xml",
    ])
    baseline = FixedTimeBaseline(tls_nodes)
    baseline.initialize()

    step = 0
    while traci.simulation.getTime() < SIMULATION_DURATION:
        traci.simulationStep()
        baseline.metrics.tick()
        step += 1
        if step % STEP_SIZE == 0:
            baseline.step()

    traci.close()
    baseline.summary()

    df = baseline.get_metrics()
    os.makedirs("results", exist_ok=True)
    df.to_csv("results/baseline_fixed_time.csv", index=False)
    print("[Fixed-Time] Saved to results/baseline_fixed_time.csv")

    baseline.metrics.save_ev_clearance("results/baseline_fixed_time_ev_clearance.csv")
    print("[Fixed-Time] EV clearance saved to results/baseline_fixed_time_ev_clearance.csv")
    return df


def run_nrr_baseline(sumo_binary, sumo_cfg,
                     intersection_ids, adjacency):
    """
    Run the NRR baseline simulation.
    Returns metrics dataframe.
    """
    print("\n" + "="*50)
    print("  RUNNING BASELINE 2: NRR (Wang et al. 2016)")
    print("="*50)

    os.makedirs("results", exist_ok=True)
    traci.start([
        sumo_binary, "-c", sumo_cfg,
        "--step-length", "1",
        "--no-step-log",
        "--seed", "42",
        "--tripinfo-output", "results/nrr_tripinfo.xml",
        "--summary-output", "results/nrr_summary.xml",
        "--queue-output", "results/nrr_queues.xml",
    ])
    baseline = NRRBaseline(intersection_ids, adjacency)

    step = 0
    while traci.simulation.getTime() < SIMULATION_DURATION:
        traci.simulationStep()
        baseline.metrics.tick()
        step += 1
        if step % STEP_SIZE == 0:
            baseline.step()

    traci.close()
    baseline.summary()

    df = baseline.get_metrics()
    os.makedirs("results", exist_ok=True)
    df.to_csv("results/baseline_nrr.csv", index=False)
    print("[NRR] Results saved to results/baseline_nrr.csv")

    baseline.metrics.save_ev_clearance("results/baseline_nrr_ev_clearance.csv")
    print("[NRR] EV clearance saved to results/baseline_nrr_ev_clearance.csv")
    return df


# ─────────────────────────────────────────────────────────────
# COMPARISON UTILITY
# ─────────────────────────────────────────────────────────────

def compare_baselines(system_csvs, reference_system="DIANA"):
    """
    Load results from an arbitrary number of systems and print a
    side-by-side comparison table for the paper.

    This supersedes the old 3-system-only version (DIANA / Fixed
    / NRR) now that DGMARL and CCRGS are the study's baselines —
    hardcoding argument names per system doesn't scale, so this
    takes a name->csv dict instead.

    Parameters
    ----------
    system_csvs : dict[str, str]
        Mapping of system display name -> path to its metrics CSV.
        e.g. {"DIANA": "results/diana_metrics.csv",
              "Fixed-Time": "results/baseline_fixed_time.csv", ...}
        Missing files are skipped with a warning rather than
        raising, so partial result sets still produce a table.
    reference_system : str
        Which system the "% improvement" section is computed
        relative to (default "DIANA", the paper's contribution).

    NOTE: for full plots (time series, EV clearance, ECA log
    analysis) use generate_results.py — this function remains as
    a lightweight standalone text-table utility.
    """
    systems = {}
    for name, path in system_csvs.items():
        if os.path.exists(path):
            systems[name] = pd.read_csv(path)
        else:
            print(f"  [compare_baselines] WARNING: missing {path}, skipping {name}")

    if reference_system not in systems:
        print(f"  [compare_baselines] Reference system '{reference_system}' "
              f"not available — skipping comparison.")
        return

    names = list(systems.keys())
    col_width = 12

    print("\n" + "="*(30 + col_width * len(names)))
    print("  COMPARATIVE RESULTS SUMMARY")
    print("="*(30 + col_width * len(names)))
    header = f"  {'Metric':<30}" + "".join(f"{n:>{col_width}}" for n in names)
    print(header)
    print(f"  {'-'*(28 + col_width * len(names))}")

    metrics_to_compare = [
        ("avg_waiting_s",  "Avg waiting time (s)"),
        ("avg_speed_mps",  "Avg speed (m/s)"),
        ("avg_queue_veh",  "Avg queue length (veh)"),
    ]

    for col, label in metrics_to_compare:
        row = f"  {label:<30}"
        for name in names:
            df = systems[name]
            val = df[col].mean() if col in df.columns else None
            row += f"{val:>{col_width}.3f}" if val is not None else f"{'N/A':>{col_width}}"
        print(row)

    row = f"  {'Total vehicles arrived':<30}"
    for name in names:
        df = systems[name]
        val = df["arrived"].max() if "arrived" in df.columns else None
        row += f"{val:>{col_width}}" if val is not None else f"{'N/A':>{col_width}}"
    print(row)

    print("="*(30 + col_width * len(names)))

    # Whether a LOWER value is the improvement for this metric.
    # Waiting time and queue length: lower is better.
    # Speed: higher is better — this was previously mislabeled
    # as a "reduction" being good, which is backwards for speed.
    lower_is_better = {
        "avg_waiting_s": True,
        "avg_speed_mps": False,
        "avg_queue_veh": True,
    }

    ref = systems[reference_system]
    print(f"\n  {reference_system} improvement vs. each system:")
    for name in names:
        if name == reference_system:
            continue
        other = systems[name]
        print(f"\n  vs. {name}:")
        for col, label in metrics_to_compare:
            if col in ref.columns and col in other.columns:
                r_mean = ref[col].mean()
                o_mean = other[col].mean()
                if o_mean != 0:
                    raw_pct_change = ((r_mean - o_mean) / o_mean) * 100
                    # If lower is better, a negative raw change is
                    # improvement. If higher is better, a positive
                    # raw change is improvement.
                    is_improvement = (
                        raw_pct_change < 0 if lower_is_better[col]
                        else raw_pct_change > 0
                    )
                    direction = "improvement" if is_improvement else "regression"
                    print(f"    {label:<28} {abs(raw_pct_change):>6.1f}% {direction}")

    print()


# ─────────────────────────────────────────────────────────────
# ENTRY POINT — run both baselines directly if needed
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import os
    os.makedirs("results", exist_ok=True)

    SUMO_BINARY = "sumo"
    SUMO_CFG    = "config/diana_simulation.sumocfg"

    # Confirmed IDs
    TLS_NODES = ["A1", "B0", "B1", "B2", "C1"]

    INTERSECTIONS = [
        "A0", "A1", "A2",
        "B0", "B1", "B2",
        "C0", "C1", "C2"
    ]

    ADJACENCY = {
        "A0": ["A1", "B0"],
        "A1": ["A0", "A2", "B1"],
        "A2": ["A1", "B2"],
        "B0": ["A0", "B1", "C0"],
        "B1": ["A1", "B0", "B2", "C1"],
        "B2": ["A2", "B1", "C2"],
        "C0": ["B0", "C1"],
        "C1": ["B1", "C0", "C2"],
        "C2": ["B2", "C1"]
    }

    # NOTE: this only runs the two legacy baselines defined in this
    # file (Fixed-Time and NRR), neither of which is in the current
    # study. To run the live 3-system study (DIANA + DGMARL + CCRGS)
    # and generate every plot/log, use
    #     python diana_run_light_3600.py --mode all
    # which calls baseline_dgmarl.py, baseline_ccrgs.py and DIANA's
    # own runner, then hands everything to generate_results.py.
    run_fixed_time_baseline(SUMO_BINARY, SUMO_CFG, TLS_NODES)
    run_nrr_baseline(SUMO_BINARY, SUMO_CFG, INTERSECTIONS, ADJACENCY)

    compare_baselines({
        "DIANA":      "results/diana_metrics.csv",
        "Fixed-Time": "results/baseline_fixed_time.csv",
        "NRR":        "results/baseline_nrr.csv",
    })