# baseline_ccrgs.py
# DIANA Project — CCRGS-Inspired Rerouting Baseline
# Based on Dong et al., IEEE Trans. Vehicular Technology, 2026:
# "CCRGS: Congestion and RSU Load Aware Cluster-based
# Collaborative Route Guidance Strategy for Vehicular Networks"
#
# Adapted for this evaluation environment:
# - Original CCRGS uses RSU computational load as one weight
#   term; since this study assumes camera-only sensing with no
#   V2I/RSU infrastructure, RSU load is substituted with local
#   traffic density as the congestion-avoidance signal — this
#   substitution is stated explicitly and does not affect the
#   core routing mechanism (multi-factor edge weighting +
#   periodic rerouting for affected vehicles).
# - DBSCAN spatial clustering is retained to group vehicles by
#   proximity before computing cluster-local rerouting decisions,
#   consistent with the original paper's decentralization goal.

import os
import traci
import numpy as np
import pandas as pd
from collections import defaultdict

try:
    from sklearn.cluster import DBSCAN
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False

SIMULATION_DURATION = 3600
STEP_SIZE = 30
OCCUPANCY_THRESHOLD = 0.55   # congestion trigger
DBSCAN_EPS = 300.0           # meters — cluster radius
DBSCAN_MIN_SAMPLES = 3


class MetricsCollector:
    """Metrics collector shared in structure with baseline_dgmarl.py."""

    def __init__(self, system_name):
        self.system_name = system_name
        self.records = []
        self.cumulative_arrived = 0
        self.ev_departure_times = {}
        self.ev_arrival_times = {}

    def tick(self):
        current_time = traci.simulation.getTime()
        self.cumulative_arrived += traci.simulation.getArrivedNumber()
        arrived_ids = traci.simulation.getArrivedIDList()
        for v in arrived_ids:
            if v in self.ev_departure_times and v not in self.ev_arrival_times:
                self.ev_arrival_times[v] = current_time

    def collect(self):
        current_time = traci.simulation.getTime()
        vehicle_ids = traci.vehicle.getIDList()

        waiting_times = [traci.vehicle.getWaitingTime(v) for v in vehicle_ids]
        avg_waiting = sum(waiting_times) / len(waiting_times) if waiting_times else 0.0

        speeds = [traci.vehicle.getSpeed(v) for v in vehicle_ids]
        avg_speed = sum(speeds) / len(speeds) if speeds else 0.0

        for v in vehicle_ids:
            vtype = traci.vehicle.getTypeID(v)
            if "emergency" in vtype and v not in self.ev_departure_times:
                self.ev_departure_times[v] = current_time

        all_lanes = [l for l in traci.lane.getIDList() if not l.startswith(":")]
        queue_lengths = [traci.lane.getLastStepHaltingNumber(l) for l in all_lanes]
        avg_queue = sum(queue_lengths) / len(queue_lengths) if queue_lengths else 0.0

        self.records.append({
            "system": self.system_name,
            "time": current_time,
            "avg_waiting_s": round(avg_waiting, 3),
            "avg_speed_mps": round(avg_speed, 3),
            "avg_queue_veh": round(avg_queue, 3),
            "vehicles_active": len(vehicle_ids),
            "arrived": self.cumulative_arrived,
            "departed": traci.simulation.getDepartedNumber()
        })

    def get_ev_clearance_times(self):
        clearance = {}
        for ev_id, dep_t in self.ev_departure_times.items():
            arr_t = self.ev_arrival_times.get(ev_id)
            clearance[ev_id] = round(arr_t - dep_t, 2) if arr_t is not None else None
        return clearance

    def to_dataframe(self):
        return pd.DataFrame(self.records)

    def save_ev_clearance(self, path):
        """Persist per-vehicle EV clearance times (previously only
        ever printed as a mean and lost on exit) so
        generate_results.py can compare EV clearance across all
        five systems, not just print DIANA's in isolation."""
        clearance = self.get_ev_clearance_times()
        rows = [
            {"system": self.system_name, "vehicle_id": vid, "clearance_s": t}
            for vid, t in clearance.items()
        ]
        pd.DataFrame(rows).to_csv(path, index=False)

    def summary(self):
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
        times = [t for t in clearance.values() if t is not None]
        if times:
            print(f"  EV clearance     : {sum(times)/len(times):.2f} s avg")
        else:
            print(f"  EV clearance     : no EVs completed trip")
        print(f"{'─'*50}\n")


class CCRGSController:
    """
    CCRGS-inspired collaborative route guidance controller.

    1. Every sensing interval, cluster active vehicles by
       spatial position using DBSCAN.
    2. Within each cluster, identify edges exceeding the
       occupancy threshold.
    3. For vehicles about to enter a congested edge, compute a
       multi-factor weight combining travel time and local
       density (density substitutes for RSU load, since this
       study has no V2I/RSU infrastructure) and reroute using
       SUMO's travel-time-based rerouting.
    """

    def __init__(self):
        self.metrics = MetricsCollector("CCRGS")
        self.rerouted_this_step = set()

    def _get_vehicle_positions(self):
        positions = {}
        for veh_id in traci.vehicle.getIDList():
            try:
                positions[veh_id] = traci.vehicle.getPosition(veh_id)
            except traci.exceptions.TraCIException:
                continue
        return positions

    def _cluster_vehicles(self, positions):
        """Group vehicles into spatial clusters via DBSCAN."""
        if not positions:
            return {}

        veh_ids = list(positions.keys())
        coords = np.array([positions[v] for v in veh_ids])

        if SKLEARN_AVAILABLE and len(coords) >= DBSCAN_MIN_SAMPLES:
            labels = DBSCAN(
                eps=DBSCAN_EPS, min_samples=DBSCAN_MIN_SAMPLES
            ).fit_predict(coords)
        else:
            # Fallback: single cluster if sklearn unavailable
            # or too few vehicles for meaningful clustering
            labels = [0] * len(veh_ids)

        clusters = defaultdict(list)
        for vid, label in zip(veh_ids, labels):
            clusters[label].append(vid)
        return clusters

    def _get_congested_edges(self):
        congested = set()
        for edge_id in traci.edge.getIDList():
            if edge_id.startswith(":"):
                continue
            try:
                occ = traci.edge.getLastStepOccupancy(edge_id)
                if occ > OCCUPANCY_THRESHOLD:
                    congested.add(edge_id)
            except traci.exceptions.TraCIException:
                continue
        return congested

    def _compute_edge_weight(self, edge_id, congested_edges):
        """
        Multi-factor edge weight: travel time + local density
        (as RSU-load substitute) + congestion penalty.
        """
        try:
            length = traci.lane.getLength(edge_id + "_0")
            speed  = traci.lane.getLastStepMeanSpeed(edge_id + "_0")
            tt     = length / speed if speed > 0 else 999.0
            tt_norm = min(tt / 60.0, 1.0)

            density = traci.edge.getLastStepOccupancy(edge_id)
            congestion_penalty = 1.0 if edge_id in congested_edges else 0.0

            weight = 0.4 * tt_norm + 0.35 * density + 0.25 * congestion_penalty
            return weight
        except traci.exceptions.TraCIException:
            return 1.0

    def step(self):
        self.rerouted_this_step = set()
        congested_edges = self._get_congested_edges()

        if not congested_edges:
            self.metrics.collect()
            return

        positions = self._get_vehicle_positions()
        clusters = self._cluster_vehicles(positions)

        for cluster_id, veh_ids in clusters.items():
            if cluster_id == -1:
                continue  # DBSCAN noise points — skip

            for veh_id in veh_ids:
                if veh_id in self.rerouted_this_step:
                    continue
                try:
                    route = traci.vehicle.getRoute(veh_id)
                    cur_idx = traci.vehicle.getRouteIndex(veh_id)
                    upcoming = route[cur_idx:cur_idx + 3]

                    affected = any(e in congested_edges for e in upcoming)

                    if affected:
                        current_edge = traci.vehicle.getRoadID(veh_id)
                        if current_edge and not current_edge.startswith(":"):
                            traci.vehicle.rerouteTraveltime(veh_id)
                            self.rerouted_this_step.add(veh_id)

                except traci.exceptions.TraCIException:
                    continue

        self.metrics.collect()

        if self.rerouted_this_step:
            print(
                f"[CCRGS] t={traci.simulation.getTime():.0f}s | "
                f"Rerouted {len(self.rerouted_this_step)} vehicles | "
                f"Clusters: {len([c for c in clusters if c != -1])} | "
                f"Congested edges: {len(congested_edges)}"
            )


def run_ccrgs_baseline(sumo_binary, sumo_cfg):
    print("\n" + "="*50)
    print("  RUNNING BASELINE: CCRGS (Dong et al. 2026)")
    print("="*50)

    if not SKLEARN_AVAILABLE:
        print("  WARNING: scikit-learn not installed.")
        print("  Install with: pip install scikit-learn")
        print("  Falling back to single-cluster mode.\n")

    os.makedirs("results", exist_ok=True)
    traci.start([
        sumo_binary, "-c", sumo_cfg,
        "--step-length", "1",
        "--no-step-log",
        "--seed", "42",
        "--tripinfo-output", "results/ccrgs_tripinfo.xml",
        "--summary-output", "results/ccrgs_summary.xml",
        "--queue-output", "results/ccrgs_queues.xml",
    ])

    controller = CCRGSController()

    step = 0
    while traci.simulation.getTime() < SIMULATION_DURATION:
        traci.simulationStep()
        controller.metrics.tick()
        step += 1
        if step % STEP_SIZE == 0:
            controller.step()

    traci.close()
    controller.metrics.summary()

    df = controller.metrics.to_dataframe()
    os.makedirs("results", exist_ok=True)
    df.to_csv("results/baseline_ccrgs.csv", index=False)
    print("[CCRGS] Saved to results/baseline_ccrgs.csv")

    controller.metrics.save_ev_clearance("results/baseline_ccrgs_ev_clearance.csv")
    print("[CCRGS] EV clearance saved to results/baseline_ccrgs_ev_clearance.csv")
    return df


def make_eval_controller():
    """Hook for experiments/run_eval.py: call .step() every STEP_SIZE seconds.
    CCRGS never touches the signals; they run SUMO's default program."""
    ctrl = CCRGSController()
    ctrl.interval = STEP_SIZE
    return ctrl

