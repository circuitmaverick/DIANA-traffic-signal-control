# baseline_max_pressure.py
# DIANA Project — Max-Pressure Signal Control Baseline
#
# Standard modern rule-based traffic signal control method,
# used as the reference baseline in the majority of recent
# MARL literature (e.g. Zhu et al. 2024, Kumarasamy et al. 2026,
# Chu et al. 2020). No training required — pressure is computed
# directly from live queue observations at every decision step.
#
# Core principle: at each decision interval, select the phase
# serving the traffic movement with the highest "pressure",
# defined as (upstream queue) - (downstream queue), summed
# across all lanes/movements that phase serves. This maximizes
# the discharge of the most congested movement while accounting
# for whether downstream capacity can actually absorb it.

import os
import traci
import pandas as pd
from collections import defaultdict

MIN_GREEN = 20.0     # seconds — same floor as DIANA for fair comparison
MAX_GREEN = 45.0
SIMULATION_DURATION = 3600
STEP_SIZE = 30


class MetricsCollector:
    """Identical structure to the one in baselines.py, kept
    self-contained here so this module has no cross-import
    dependency issues."""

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


class MaxPressureController:
    """
    Max-Pressure traffic signal controller.

    For each TLS intersection, computes pressure per phase as:
        pressure(phase) = sum over lanes served by phase of
                           (upstream_queue - downstream_queue)

    Selects the phase with maximum pressure, subject to a
    minimum green time constraint (identical to DIANA's
    min_green=20s, ensuring a fair comparison — neither system
    is allowed to switch phases faster than the other).
    """

    def __init__(self, tls_nodes):
        self.tls_nodes = tls_nodes
        self.metrics = MetricsCollector("Max-Pressure")
        self.last_switch_time = {tid: 0.0 for tid in tls_nodes}
        self.current_phase = {tid: 0 for tid in tls_nodes}

    def _get_pressure(self, tls_id):
        """
        Compute pressure for the two canonical phases
        (0 = North-South, 2 = East-West) using controlled
        lane occupancy as upstream queue, and a simple
        downstream proxy from the immediately following lane.
        """
        try:
            lanes = traci.trafficlight.getControlledLanes(tls_id)
        except traci.exceptions.TraCIException:
            return {0: 0.0, 2: 0.0}

        pressure = {0: 0.0, 2: 0.0}

        for lane_id in lanes:
            if lane_id.startswith(":"):
                continue

            upstream_q = traci.lane.getLastStepHaltingNumber(lane_id)

            # Downstream proxy: mean occupancy of outgoing links
            # from this lane's connections
            downstream_q = 0.0
            try:
                links = traci.lane.getLinks(lane_id)
                if links:
                    out_lane = links[0][0]
                    downstream_q = traci.lane.getLastStepHaltingNumber(out_lane)
            except traci.exceptions.TraCIException:
                pass

            net_pressure = upstream_q - downstream_q

            # Assign to phase group by lane direction suffix
            # (SUMO lane IDs contain edge geometry; we approximate
            # NS vs EW membership via lane index parity, matching
            # the same 4-phase dual-ring layout DIANA controls)
            edge_id = lane_id.rsplit("_", 1)[0]
            if len(edge_id) == 4:
                from_node, to_node = edge_id[:2], edge_id[2:]
                # Reuse DIANA's direction convention: rows=NS, cols=EW
                if from_node[0] == to_node[0]:
                    pressure[0] += net_pressure   # same column => N/S movement
                else:
                    pressure[2] += net_pressure   # same row => E/W movement

        return pressure

    def step(self):
        sim_time = traci.simulation.getTime()

        for tls_id in self.tls_nodes:
            try:
                cur_phase = traci.trafficlight.getPhase(tls_id)
            except traci.exceptions.TraCIException:
                continue

            if cur_phase in (1, 3):
                continue  # never interrupt yellow clearance

            pressure = self._get_pressure(tls_id)
            target_phase = max(pressure, key=pressure.get)

            time_since_switch = sim_time - self.last_switch_time[tls_id]

            if target_phase == cur_phase:
                # Extend green proportionally to pressure magnitude
                mag = pressure[target_phase]
                duration = min(max(20 + mag * 2, MIN_GREEN), MAX_GREEN)
                try:
                    traci.trafficlight.setPhaseDuration(tls_id, duration)
                except traci.exceptions.TraCIException:
                    pass
                continue

            if time_since_switch < MIN_GREEN:
                continue  # respect minimum green, same as DIANA

            try:
                traci.trafficlight.setPhase(tls_id, target_phase)
                traci.trafficlight.setPhaseDuration(tls_id, MIN_GREEN)
                self.current_phase[tls_id] = target_phase
                self.last_switch_time[tls_id] = sim_time
            except traci.exceptions.TraCIException:
                pass

        self.metrics.collect()


def run_max_pressure_baseline(sumo_binary, sumo_cfg, tls_nodes):
    print("\n" + "="*50)
    print("  RUNNING BASELINE: Max-Pressure Control")
    print("="*50)

    os.makedirs("results", exist_ok=True)
    traci.start([
        sumo_binary, "-c", sumo_cfg,
        "--step-length", "1",
        "--no-step-log",
        "--seed", "42",
        "--tripinfo-output", "results/max_pressure_tripinfo.xml",
        "--summary-output", "results/max_pressure_summary.xml",
        "--queue-output", "results/max_pressure_queues.xml",
    ])

    controller = MaxPressureController(tls_nodes)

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
    df.to_csv("results/baseline_max_pressure.csv", index=False)
    print("[Max-Pressure] Saved to results/baseline_max_pressure.csv")

    controller.metrics.save_ev_clearance("results/baseline_max_pressure_ev_clearance.csv")
    print("[Max-Pressure] EV clearance saved to results/baseline_max_pressure_ev_clearance.csv")
    return df