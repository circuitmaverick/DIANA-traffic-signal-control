# baseline_dgmarl.py
# DIANA Project — DGMARL Learned Signal-Control Baseline
#
# Reimplementation of:
#   V. K. Kumarasamy, P. Sun, Y. Liang, D. Wu, M. Sartipi,
#   "A Decentralized Traffic Signal Control Framework Using Multi-Agent
#    Reinforcement Learning With Real-World Operational Constraints,"
#   IEEE Internet of Things Journal, early access 2026.
#   DOI: 10.1109/JIOT.2026.3688386
#
# WHY THIS BASELINE
# -----------------
# Its control loop has the same shape as DIANA's:
#   score directions -> argmax -> rule-based retain/switch -> min-green gate
# which is DIANA's Eq. (9) -> Eq. (12) -> Eq. (14). The two therefore differ
# almost entirely in HOW the directional score is produced: a trained
# multi-head GAT policy here, versus DIANA's training-free EMA + pressure.
# Any performance gap is attributable to the scoring mechanism rather than to
# the surrounding control logic.
#
# FIDELITY NOTES (what is from the paper vs. what is ours)
# --------------------------------------------------------
# FROM THE PAPER:
#   - State (their Eq. 1): [q, o, p, phi, phi_Tg, D] per approach
#   - Two-stage action (their Eqs. 4-5): learned direction argmax, then a
#     RULE-BASED (not learned) retain-or-switch feasibility check
#   - Transition lockout (their Eqs. 7-8): no action during yellow/all-red
#   - Reward (their Eq. 9) with alpha1=0.4, alpha2=alpha3=alpha4=0.2
#   - Multi-head GAT aggregating upstream features at the APPROACH level
#   - PPO + GAE + clipped surrogate objective
#
# OURS (the paper does not state these — declare them in the write-up):
#   - gamma=0.99, lam=0.95, clip_eps=0.2, lr=3e-4, epochs=4, minibatch=64
#   - Training episode count and rollout horizon
#   - Pedestrian recall is set to 0 throughout (no pedestrians in the demand)
#   - Applied to a 3x3 grid rather than the paper's real-world corridor
#
# FAIRNESS CONTRACT WITH DIANA AND CCRGS
# --------------------------------------
#   - Same 30 s control interval (DELTA_T)
#   - Same 20 s minimum green (MIN_GREEN)
#   - Same 45 s maximum green (MAX_GREEN)
#   - Identical MetricsCollector to baseline_ccrgs.py / baseline_max_pressure.py
#   - Same seed, same .sumocfg, same route file
#
# USAGE
#   from controller.baseline_dgmarl import run_dgmarl_baseline
#   run_dgmarl_baseline("sumo", "config/diana_simulation.sumocfg")
#
# Requires: torch (CPU is fine for this network size).
#   pip install torch --index-url https://download.pytorch.org/whl/cpu

import os
import json
import random
import traci
import numpy as np
import pandas as pd
from collections import defaultdict

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

# ─────────────────────────────────────────────────────────────
# CONFIGURATION — kept identical to DIANA where fairness demands it
# ─────────────────────────────────────────────────────────────
SIMULATION_DURATION = 3600
DELTA_T             = 30      # control interval (s) — matches DIANA
MIN_GREEN           = 20.0    # matches DIANA + Max-Pressure
MAX_GREEN           = 45.0    # matches DIANA + Max-Pressure
Q_NORM              = 50.0    # queue normalisation, matches DIANA's Q_max
OUTFLOW_HORIZON     = 10.0    # H in their Eq. (2), seconds
V_NORM              = 13.89   # 50 km/h reference speed for outflow estimate

DIRECTIONS = ["N", "S", "E", "W"]

TLS_NODES = {"A1", "B0", "B1", "B2", "C1"}
ALL_NODES = ["A0", "A1", "A2", "B0", "B1", "B2", "C0", "C1", "C2"]

ADJACENCY = {
    "A0": ["A1", "B0"],
    "A1": ["A0", "A2", "B1"],
    "A2": ["A1", "B2"],
    "B0": ["A0", "B1", "C0"],
    "B1": ["A1", "B0", "B2", "C1"],
    "B2": ["A2", "B1", "C2"],
    "C0": ["B0", "C1"],
    "C1": ["B1", "C0", "C2"],
    "C2": ["B2", "C1"],
}

# Same map as diana_controller.py — kept in sync deliberately so both
# controllers resolve lane -> direction identically.
EDGE_DIRECTION_MAP = {
    ("A0", "A1"): "S", ("A1", "A2"): "S", ("A2", "A1"): "N", ("A1", "A0"): "N",
    ("B0", "B1"): "S", ("B1", "B2"): "S", ("B2", "B1"): "N", ("B1", "B0"): "N",
    ("C0", "C1"): "S", ("C1", "C2"): "S", ("C2", "C1"): "N", ("C1", "C0"): "N",
    ("A0", "B0"): "E", ("B0", "C0"): "E", ("C0", "B0"): "W", ("B0", "A0"): "W",
    ("A1", "B1"): "E", ("B1", "C1"): "E", ("C1", "B1"): "W", ("B1", "A1"): "W",
    ("A2", "B2"): "E", ("B2", "C2"): "E", ("C2", "B2"): "W", ("B2", "A2"): "W",
}

# Reward weights — STATED IN THE PAPER (their Eq. 9)
ALPHA_DELAY = 0.4
ALPHA_STOP  = 0.2
ALPHA_TRANS = 0.2
ALPHA_WAIT  = 0.2

# PPO hyperparameters — NOT stated in the paper. Ours. Declare them.
GAMMA          = 0.99
GAE_LAMBDA     = 0.95
CLIP_EPS       = 0.2
LR             = 3e-4
PPO_EPOCHS     = 4
MINIBATCH_SIZE = 64
ENTROPY_COEF   = 0.01
VALUE_COEF     = 0.5
MAX_GRAD_NORM  = 0.5

TRAIN_EPISODES = 60       # raise until the reward curve flattens

# ── [FIX INFRA-1] Same signal infrastructure fixes as DIANA (2026-10-27) ──
# Found in DIANA, present here identically, and fixed here for the same
# reasons so the comparison stays fair. None of these touch the learning.
#   * phase map read from the signal program, not assumed (0 = N/S was
#     wrong at B0 and B2, where phase 0 serves E/W);
#   * each controlled lane counted once (getControlledLanes repeats a lane
#     once per movement);
#   * the controller OWNS the signal: a "retain" re-pins the green so SUMO's
#     static 42 s program cannot advance it underneath the agent, and green
#     time is measured from when the green really started;
#   * MAX_GREEN is enforced (Eq. 5 retain-unless-max-green; the code
#     returned "retain" in both branches, so max green never ended a phase);
#   * decisions on the same 3 s tick DIANA's switching law now uses.
FIXED_INFRA = True
DECISION_INTERVAL = 3 if FIXED_INFRA else DELTA_T
FEATURES_PER_DIRECTION = 6  # queue, speed, wait, outflow, ped-recall, is-served
STATIC_FEATURES        = 2  # elapsed green (normalised), current phase


# ─────────────────────────────────────────────────────────────
# METRICS — byte-identical in behaviour to the other baselines
# ─────────────────────────────────────────────────────────────
class MetricsCollector:
    """Identical structure to baseline_ccrgs.py / baseline_max_pressure.py."""

    def __init__(self, system_name):
        self.system_name = system_name
        self.records = []
        self.cumulative_arrived = 0
        self.ev_departure_times = {}
        self.ev_arrival_times = {}

    def tick(self):
        current_time = traci.simulation.getTime()
        self.cumulative_arrived += traci.simulation.getArrivedNumber()
        for v in traci.simulation.getArrivedIDList():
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
            "departed": traci.simulation.getDepartedNumber(),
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
        clearance = self.get_ev_clearance_times()
        rows = [{"system": self.system_name, "vehicle_id": vid, "clearance_s": t}
                for vid, t in clearance.items()]
        pd.DataFrame(rows).to_csv(path, index=False)

    def summary(self):
        df = self.to_dataframe()
        if df.empty:
            print(f"[{self.system_name}] No data collected.")
            return
        print(f"\n{'-'*50}")
        print(f"  BASELINE SUMMARY — {self.system_name}")
        print(f"{'-'*50}")
        print(f"  Avg waiting time : {df['avg_waiting_s'].mean():.2f} s")
        print(f"  Avg speed        : {df['avg_speed_mps'].mean():.2f} m/s")
        print(f"  Avg queue length : {df['avg_queue_veh'].mean():.2f} veh/lane")
        print(f"  Total arrived    : {self.cumulative_arrived} vehicles")
        clearance = self.get_ev_clearance_times()
        times = [t for t in clearance.values() if t is not None]
        if times:
            print(f"  EV clearance     : {sum(times)/len(times):.2f} s avg "
                  f"({len(times)}/{len(clearance)} EVs completed)")
        else:
            print(f"  EV clearance     : no EVs completed trip")
        print(f"{'-'*50}\n")


# ─────────────────────────────────────────────────────────────
# NETWORK — multi-head GAT encoder + actor + critic
# Their Section IV-A. One instance shared across agents (parameter
# sharing), which is standard for homogeneous-agent MARL and keeps the
# sample budget tractable on a 5-intersection network.
# ─────────────────────────────────────────────────────────────
if TORCH_AVAILABLE:

    class MultiHeadGATLayer(nn.Module):
        """
        Multi-head graph attention over NEIGHBOUR APPROACH-LEVEL features.

        The paper's stated contribution over prior GNN work is that
        aggregation happens at the approach level rather than the node
        level, preserving movement-specific information. We therefore keep
        each neighbour's per-direction feature block intact rather than
        mean-pooling it into a single node embedding before attention.
        """

        def __init__(self, in_dim, out_dim, n_heads=4):
            super().__init__()
            self.n_heads = n_heads
            self.out_dim = out_dim
            self.W = nn.Linear(in_dim, out_dim * n_heads, bias=False)
            self.a_src = nn.Parameter(torch.empty(n_heads, out_dim))
            self.a_dst = nn.Parameter(torch.empty(n_heads, out_dim))
            nn.init.xavier_uniform_(self.W.weight)
            nn.init.xavier_uniform_(self.a_src)
            nn.init.xavier_uniform_(self.a_dst)

        def forward(self, self_feat, neigh_feats, neigh_mask):
            """
            self_feat   : (B, in_dim)
            neigh_feats : (B, N, in_dim)      N = max neighbours (padded)
            neigh_mask  : (B, N)              1 = real neighbour, 0 = padding
            returns     : (B, out_dim * n_heads)
            """
            B, N, _ = neigh_feats.shape
            H, D = self.n_heads, self.out_dim

            h_self = self.W(self_feat).view(B, H, D)
            h_neigh = self.W(neigh_feats).view(B, N, H, D)

            e_src = (h_self * self.a_src.unsqueeze(0)).sum(-1)           # (B,H)
            e_dst = (h_neigh * self.a_dst.view(1, 1, H, D)).sum(-1)      # (B,N,H)
            e = F.leaky_relu(e_src.unsqueeze(1) + e_dst, negative_slope=0.2)

            mask = neigh_mask.unsqueeze(-1).bool()
            e = e.masked_fill(~mask, float("-inf"))
            # A node with zero real neighbours would give an all -inf row;
            # guard so softmax cannot produce NaN.
            all_masked = (~mask).all(dim=1, keepdim=True)
            e = torch.where(all_masked.expand_as(e), torch.zeros_like(e), e)
            attn = torch.softmax(e, dim=1)
            attn = torch.where(all_masked.expand_as(attn),
                               torch.zeros_like(attn), attn)

            out = (attn.unsqueeze(-1) * h_neigh).sum(dim=1)              # (B,H,D)
            out = out + h_self                                          # residual
            return out.reshape(B, H * D)

    class ActorCritic(nn.Module):
        """
        Directional graph encoder -> actor (direction priorities) + critic.
        The actor scores the four approach directions; the retain/switch
        decision is NOT learned (rule-based, per their Eq. 5).
        """

        def __init__(self, in_dim, hidden=64, n_heads=4, n_directions=4):
            super().__init__()
            self.encoder = nn.Sequential(
                nn.Linear(in_dim, hidden), nn.ReLU(),
                nn.Linear(hidden, hidden), nn.ReLU(),
            )
            self.gat = MultiHeadGATLayer(hidden, hidden // n_heads, n_heads)
            self.actor = nn.Sequential(
                nn.Linear(hidden, hidden), nn.ReLU(),
                nn.Linear(hidden, n_directions),
            )
            self.critic = nn.Sequential(
                nn.Linear(hidden, hidden), nn.ReLU(),
                nn.Linear(hidden, 1),
            )

        def forward(self, self_feat, neigh_feats, neigh_mask):
            h_self = self.encoder(self_feat)
            h_neigh = self.encoder(neigh_feats)
            z = self.gat(h_self, h_neigh, neigh_mask)
            return self.actor(z), self.critic(z).squeeze(-1)

        def act(self, self_feat, neigh_feats, neigh_mask, action_mask=None,
                deterministic=False):
            logits, value = self.forward(self_feat, neigh_feats, neigh_mask)
            if action_mask is not None:
                logits = logits.masked_fill(~action_mask.bool(), float("-inf"))
            dist = torch.distributions.Categorical(logits=logits)
            action = logits.argmax(-1) if deterministic else dist.sample()
            return action, dist.log_prob(action), dist.entropy(), value


# ─────────────────────────────────────────────────────────────
# AGENT — one per signalised intersection
# ─────────────────────────────────────────────────────────────
class DGMARLAgent:
    """
    Implements the paper's operational-feasibility layer.

    IMPORTANT: the retain/switch decision (their Eq. 5) is a RULE, not a
    learned action. Only the direction priority (their Eq. 4) is learned.
    Getting this wrong would make the baseline stronger or weaker than the
    published method for the wrong reason.
    """

    def __init__(self, node_id):
        self.id = node_id
        self.neighbors = [n for n in ADJACENCY[node_id] if n in TLS_NODES]
        self.last_switch_time = 0.0
        self.current_phase = 0
        self.phase_start_time = 0.0
        self.prev_total_wait = 0.0
        self.prev_stops = 0
        self.switch_count = 0
        self.lane_cache = None
        self._svc = None
        self._seen_phase = None

    # ---------- sensing ----------
    def _controlled_lanes(self):
        if self.lane_cache is None:
            try:
                self.lane_cache = [l for l in traci.trafficlight.getControlledLanes(self.id)
                                   if not l.startswith(":")]
                if FIXED_INFRA:
                    self.lane_cache = list(dict.fromkeys(self.lane_cache))
            except traci.exceptions.TraCIException:
                self.lane_cache = []
        return self.lane_cache

    @staticmethod
    def _lane_direction(lane_id):
        edge_id = lane_id.rsplit("_", 1)[0]
        if edge_id.startswith(":") or len(edge_id) != 4:
            return None
        return EDGE_DIRECTION_MAP.get((edge_id[:2], edge_id[2:]))

    def observe(self):
        """
        Build the directional state of their Eq. (1):
            s = [q, o, p, phi, phi_Tg, D]
        Returned as a flat feature vector plus a per-direction validity mask.
        """
        per_dir = {d: {"count": 0.0, "speed": 0.0, "wait": 0.0,
                       "outflow": 0.0, "n_lanes": 0} for d in DIRECTIONS}

        for lane in self._controlled_lanes():
            d = self._lane_direction(lane)
            if d is None:
                continue
            try:
                n = traci.lane.getLastStepVehicleNumber(lane)
                v = traci.lane.getLastStepMeanSpeed(lane)
                w = traci.lane.getWaitingTime(lane)
            except traci.exceptions.TraCIException:
                continue
            b = per_dir[d]
            b["count"] += n
            b["speed"] += v
            b["wait"] += w
            b["n_lanes"] += 1

        try:
            sim_time = traci.simulation.getTime()
            cur_phase = traci.trafficlight.getPhase(self.id)
        except traci.exceptions.TraCIException:
            sim_time, cur_phase = 0.0, 0

        if FIXED_INFRA:
            self._track(sim_time, cur_phase)
        elapsed = min((sim_time - self.phase_start_time) / MAX_GREEN, 2.0)
        served = self._directions_served(cur_phase)

        feats, mask = [], []
        for d in DIRECTIONS:
            b = per_dir[d]
            valid = b["n_lanes"] > 0
            nl = max(b["n_lanes"], 1)
            q = min(b["count"] / Q_NORM, 1.0)
            spd = (b["speed"] / nl) / V_NORM if valid else 0.0
            wait = min((b["wait"] / nl) / 100.0, 1.0)
            # Their Eq. (2): outflow is zero on a red or empty approach.
            if (d not in served) or b["count"] == 0 or spd <= 0:
                outflow = 0.0
            else:
                outflow = min(OUTFLOW_HORIZON * (b["speed"] / nl) / max(V_NORM, 1e-6),
                              b["count"]) / Q_NORM
            ped_recall = 0.0        # no pedestrians in this demand — declared
            is_served = 1.0 if d in served else 0.0
            feats.extend([q, spd, wait, outflow, ped_recall, is_served])
            mask.append(1.0 if valid else 0.0)

        feats.extend([elapsed, float(cur_phase) / 3.0])
        return np.array(feats, dtype=np.float32), np.array(mask, dtype=np.float32)

    def service(self):
        """[FIX INFRA-1] green phase -> {direction: share released}, from the program."""
        if self._svc is None:
            links = traci.trafficlight.getControlledLinks(self.id)
            phases = traci.trafficlight.getAllProgramLogics(self.id)[0].phases
            total = {}
            for lk in links:
                if lk:
                    d = self._lane_direction(lk[0][0])
                    if d:
                        total[d] = total.get(d, 0) + 1
            svc = {}
            for i, ph in enumerate(phases):
                if "y" in ph.state or not any(c in "Gg" for c in ph.state):
                    continue
                cnt = {}
                for k, c in enumerate(ph.state):
                    if c in "Gg" and k < len(links) and links[k]:
                        d = self._lane_direction(links[k][0][0])
                        if d:
                            cnt[d] = cnt.get(d, 0) + 1
                svc[i] = {d: cnt[d] / total[d] for d in cnt}
            self._svc = svc
        return self._svc

    def _directions_served(self, phase):
        if FIXED_INFRA:
            return set(self.service().get(phase, {}).keys())
        if phase == 0:
            return {"N", "S"}
        if phase == 2:
            return {"E", "W"}
        return set()          # 1 and 3 are yellow/all-red

    def _phase_for(self, d):
        if not FIXED_INFRA:
            return 0 if d in ("N", "S") else 2
        svc = self.service()
        return max(svc, key=lambda p: (svc[p].get(d, 0.0), -sum(svc[p].values())))

    def _track(self, sim_time, cur_phase):
        if cur_phase != self._seen_phase:
            if cur_phase in self.service():
                self.phase_start_time = sim_time
            self._seen_phase = cur_phase

    # ---------- their Eq. (5): rule-based retain/switch ----------
    def apply_action(self, direction_idx):
        """
        Stage 2. Not learned. Returns True if a switch was executed.

        Retain if the active phase already serves the chosen direction and
        max green is not reached; force retain while min green is unmet;
        otherwise switch. No action is issued during yellow/all-red
        (their Eqs. 7-8 transition lockout).
        """
        d = DIRECTIONS[direction_idx]
        try:
            sim_time = traci.simulation.getTime()
            cur_phase = traci.trafficlight.getPhase(self.id)
        except traci.exceptions.TraCIException:
            return False

        if FIXED_INFRA:
            self._track(sim_time, cur_phase)
            if cur_phase not in self.service():
                return False                   # transition lockout
            target_phase = self._phase_for(d)
            elapsed = sim_time - self.phase_start_time
            retain = (target_phase == cur_phase and elapsed < MAX_GREEN) \
                or elapsed < MIN_GREEN
            if retain:
                try:   # hold: SUMO's static program must not advance it
                    traci.trafficlight.setPhaseDuration(self.id, DECISION_INTERVAL + 2)
                except traci.exceptions.TraCIException:
                    pass
                return False
        else:
            if cur_phase in (1, 3):
                return False                       # transition lockout

            target_phase = 0 if d in ("N", "S") else 2
            elapsed = sim_time - self.last_switch_time

            if target_phase == cur_phase:
                if elapsed < MAX_GREEN:
                    return False                   # retain
                return False

            if elapsed < MIN_GREEN:
                return False                       # min-green gate

        # ── Transition THROUGH the yellow clearance phase ──
        # Their Eqs. (7)-(8): a switch is followed by the mandatory yellow
        # and all-red intervals before the next green is served.
        #
        # This matters far more than it looks. Calling
        #     setPhase(tls, target_green)
        # jumps straight from one green to the other and SKIPS the yellow,
        # so vehicles already committed to the intersection are shown an
        # instant red. SUMO then logs
        #     "performs emergency braking ... because of a red traffic light"
        # and those vehicles stop dead inside the junction. Every such event
        # inflates waiting time, adds a stop, and can block the box.
        #
        # The programs in diana_network.net.xml are the standard 4-phase
        # ring: 0 = NS green, 1 = yellow, 2 = EW green, 3 = yellow. Advancing
        # to (cur_phase + 1) therefore sets the correct yellow, and SUMO's
        # own program then rolls on to the opposite green by itself.
        try:
            n_phases = len(traci.trafficlight.getAllProgramLogics(self.id)[0].phases)
            yellow_phase = (cur_phase + 1) % n_phases
            traci.trafficlight.setPhase(self.id, yellow_phase)
            self.current_phase = target_phase
            self.last_switch_time = sim_time
            self.phase_start_time = sim_time
            self.switch_count += 1
            return True
        except (traci.exceptions.TraCIException, IndexError):
            return False

    # ---------- their Eq. (9): reward ----------
    def compute_reward(self, switched):
        total_wait, stops, n = 0.0, 0, 0
        if FIXED_INFRA:
            try:
                served = self._directions_served(traci.trafficlight.getPhase(self.id))
            except traci.exceptions.TraCIException:
                served = set()
        else:
            served = self._directions_served(self.current_phase)
        unserved_queue = 0.0

        for lane in self._controlled_lanes():
            try:
                total_wait += traci.lane.getWaitingTime(lane)
                stops += traci.lane.getLastStepHaltingNumber(lane)
                n += 1
                d = self._lane_direction(lane)
                if d is not None and d not in served:
                    unserved_queue += traci.lane.getLastStepHaltingNumber(lane)
            except traci.exceptions.TraCIException:
                continue

        n = max(n, 1)
        l_delay = min((total_wait / n) / 100.0, 1.0)
        l_stop = min((stops / n) / 10.0, 1.0)
        l_trans = 1.0 if switched else 0.0
        l_wait = min((unserved_queue / n) / 10.0, 1.0)

        return -(ALPHA_DELAY * l_delay + ALPHA_STOP * l_stop
                 + ALPHA_TRANS * l_trans + ALPHA_WAIT * l_wait)


# ─────────────────────────────────────────────────────────────
# CONTROLLER
# ─────────────────────────────────────────────────────────────
class DGMARLController:
    def __init__(self, model=None, deterministic=True, collect_metrics=True):
        if not TORCH_AVAILABLE:
            raise RuntimeError(
                "PyTorch is required for the DGMARL baseline.\n"
                "  pip install torch --index-url https://download.pytorch.org/whl/cpu"
            )
        self.agents = {nid: DGMARLAgent(nid) for nid in sorted(TLS_NODES)}
        self.order = sorted(TLS_NODES)
        self.in_dim = len(DIRECTIONS) * FEATURES_PER_DIRECTION + STATIC_FEATURES
        self.max_neigh = max(len(a.neighbors) for a in self.agents.values())
        self.model = model or ActorCritic(self.in_dim)
        self.deterministic = deterministic
        self.metrics = MetricsCollector("DGMARL") if collect_metrics else None

    def _batch(self):
        obs, masks = {}, {}
        for nid, agent in self.agents.items():
            obs[nid], masks[nid] = agent.observe()

        self_feats, neigh_feats, neigh_masks, act_masks = [], [], [], []
        for nid in self.order:
            self_feats.append(obs[nid])
            act_masks.append(masks[nid] if masks[nid].sum() > 0
                             else np.ones_like(masks[nid]))
            nb = self.agents[nid].neighbors
            blk = np.zeros((self.max_neigh, self.in_dim), dtype=np.float32)
            m = np.zeros(self.max_neigh, dtype=np.float32)
            for i, n in enumerate(nb[:self.max_neigh]):
                blk[i] = obs[n]
                m[i] = 1.0
            neigh_feats.append(blk)
            neigh_masks.append(m)

        return (torch.from_numpy(np.stack(self_feats)),
                torch.from_numpy(np.stack(neigh_feats)),
                torch.from_numpy(np.stack(neigh_masks)),
                torch.from_numpy(np.stack(act_masks)))

    def step(self, store=None):
        sf, nf, nm, am = self._batch()
        with torch.no_grad():
            actions, logps, _, values = self.model.act(
                sf, nf, nm, action_mask=am, deterministic=self.deterministic)

        switched = {}
        for i, nid in enumerate(self.order):
            switched[nid] = self.agents[nid].apply_action(int(actions[i].item()))

        rewards = np.array([self.agents[nid].compute_reward(switched[nid])
                            for nid in self.order], dtype=np.float32)

        if store is not None:
            store.append({
                "self": sf, "neigh": nf, "nmask": nm, "amask": am,
                "action": actions, "logp": logps,
                "value": values, "reward": torch.from_numpy(rewards),
            })

        if self.metrics is not None:
            self.metrics.collect()
        return rewards.mean()


# ─────────────────────────────────────────────────────────────
# PPO TRAINING — their Section IV-B
# ─────────────────────────────────────────────────────────────
def _gae(rewards, values, gamma=GAMMA, lam=GAE_LAMBDA):
    T, N = rewards.shape
    adv = torch.zeros_like(rewards)
    last = torch.zeros(N)
    for t in reversed(range(T)):
        nxt = values[t + 1] if t + 1 < T else torch.zeros(N)
        delta = rewards[t] + gamma * nxt - values[t]
        last = delta + gamma * lam * last
        adv[t] = last
    return adv, adv + values


def train_dgmarl(sumo_binary, sumo_cfg, episodes=TRAIN_EPISODES,
                 seed=42, out_dir="results", verbose=True):
    """
    Train to convergence, then save the policy and the reward curve.

    RECORD THE WALL-CLOCK TIME AND HARDWARE THIS TAKES. It is the number
    that supports DIANA's GPU-free claim, and it costs nothing to log.
    """
    import time
    if not TORCH_AVAILABLE:
        raise RuntimeError("PyTorch is required. pip install torch")

    os.makedirs(out_dir, exist_ok=True)
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    ctrl = DGMARLController(deterministic=False, collect_metrics=False)
    opt = torch.optim.Adam(ctrl.model.parameters(), lr=LR)
    curve, t0 = [], time.time()

    for ep in range(episodes):
        # [FIX ECA-5] The .sumocfg declares its tripinfo/summary/queue outputs
        # as ../results/diana_*.xml. Without an override here, all training
        # episodes write into DIANA's result filenames and silently clobber
        # them -- run_dgmarl_baseline() below overrides all three correctly,
        # this path did not. Training XML is never analysed, so point it at a
        # scratch prefix rather than inventing per-episode filenames.
        traci.start([sumo_binary, "-c", sumo_cfg, "--step-length", "1",
                     "--no-step-log", "--seed", str(seed),
                     "--no-warnings", "true",
                     "--tripinfo-output", "results/_dgmarl_train_tripinfo.xml",
                     "--summary-output", "results/_dgmarl_train_summary.xml",
                     "--queue-output", "results/_dgmarl_train_queues.xml"])
        for a in ctrl.agents.values():
            a.__init__(a.id)

        buf, step = [], 0
        while traci.simulation.getTime() < SIMULATION_DURATION:
            traci.simulationStep()
            step += 1
            if step % DECISION_INTERVAL == 0:
                ctrl.step(store=buf)
        traci.close()

        if not buf:
            continue

        rewards = torch.stack([b["reward"] for b in buf])
        values = torch.stack([b["value"] for b in buf])
        adv, ret = _gae(rewards, values)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        sf = torch.cat([b["self"] for b in buf])
        nf = torch.cat([b["neigh"] for b in buf])
        nm = torch.cat([b["nmask"] for b in buf])
        am = torch.cat([b["amask"] for b in buf])
        ac = torch.cat([b["action"] for b in buf])
        lp = torch.cat([b["logp"] for b in buf])
        adv_f, ret_f = adv.reshape(-1), ret.reshape(-1)

        idx = np.arange(len(ac))
        for _ in range(PPO_EPOCHS):
            np.random.shuffle(idx)
            for s in range(0, len(idx), MINIBATCH_SIZE):
                mb = idx[s:s + MINIBATCH_SIZE]
                logits, v = ctrl.model(sf[mb], nf[mb], nm[mb])
                logits = logits.masked_fill(~am[mb].bool(), float("-inf"))
                dist = torch.distributions.Categorical(logits=logits)
                new_lp = dist.log_prob(ac[mb])
                ratio = torch.exp(new_lp - lp[mb])
                s1 = ratio * adv_f[mb]
                s2 = torch.clamp(ratio, 1 - CLIP_EPS, 1 + CLIP_EPS) * adv_f[mb]
                loss = (-torch.min(s1, s2).mean()
                        + VALUE_COEF * F.mse_loss(v, ret_f[mb])
                        - ENTROPY_COEF * dist.entropy().mean())
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(ctrl.model.parameters(), MAX_GRAD_NORM)
                opt.step()

        ep_r = rewards.mean().item()
        curve.append({"episode": ep, "mean_reward": ep_r})
        if verbose:
            print(f"[DGMARL] episode {ep+1}/{episodes}  mean_reward={ep_r:.4f}")

    elapsed = time.time() - t0
    torch.save(ctrl.model.state_dict(), os.path.join(out_dir, "dgmarl_policy.pt"))
    pd.DataFrame(curve).to_csv(os.path.join(out_dir, "dgmarl_training_curve.csv"),
                               index=False)
    meta = {
        "episodes": episodes,
        "training_wall_clock_s": round(elapsed, 1),
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "torch_version": torch.__version__,
        "hyperparameters_not_from_paper": {
            "gamma": GAMMA, "gae_lambda": GAE_LAMBDA, "clip_eps": CLIP_EPS,
            "lr": LR, "ppo_epochs": PPO_EPOCHS, "minibatch": MINIBATCH_SIZE,
        },
    }
    with open(os.path.join(out_dir, "dgmarl_training_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print(f"\n[DGMARL] Training done in {elapsed/60:.1f} min on {meta['device']}.")
    print(f"[DGMARL] Policy -> {out_dir}/dgmarl_policy.pt")
    print(f"[DGMARL] CHECK {out_dir}/dgmarl_training_curve.csv — if the reward "
          f"is still climbing at episode {episodes}, raise TRAIN_EPISODES.\n")
    return ctrl.model


# ─────────────────────────────────────────────────────────────
# EVALUATION — same interface as the other baselines
# ─────────────────────────────────────────────────────────────
def run_dgmarl_baseline(sumo_binary, sumo_cfg, policy_path="results_v2/dgmarl_policy.pt",
                        train_if_missing=True, episodes=TRAIN_EPISODES):
    print("\n" + "=" * 50)
    print("  RUNNING BASELINE: DGMARL (Kumarasamy et al. 2026)")
    print("=" * 50)

    if not TORCH_AVAILABLE:
        print("  ERROR: PyTorch not installed — DGMARL baseline skipped.")
        print("  pip install torch --index-url https://download.pytorch.org/whl/cpu")
        return None

    os.makedirs("results", exist_ok=True)

    if not os.path.exists(policy_path):
        if not train_if_missing:
            print(f"  ERROR: no trained policy at {policy_path}.")
            return None
        print(f"  No policy at {policy_path} — training first "
              f"({episodes} episodes).")
        train_dgmarl(sumo_binary, sumo_cfg, episodes=episodes)

    ctrl = DGMARLController(deterministic=True, collect_metrics=True)
    ctrl.model.load_state_dict(torch.load(policy_path, map_location="cpu"))
    ctrl.model.eval()

    traci.start([
        sumo_binary, "-c", sumo_cfg,
        "--step-length", "1",
        "--no-step-log",
        "--seed", "42",
        "--tripinfo-output", "results/dgmarl_tripinfo.xml",
        "--summary-output", "results/dgmarl_summary.xml",
        "--queue-output", "results/dgmarl_queues.xml",
    ])

    step = 0
    while traci.simulation.getTime() < SIMULATION_DURATION:
        traci.simulationStep()
        ctrl.metrics.tick()
        step += 1
        if step % DECISION_INTERVAL == 0:
            ctrl.step()

    traci.close()
    ctrl.metrics.summary()

    df = ctrl.metrics.to_dataframe()
    df.to_csv("results/baseline_dgmarl.csv", index=False)
    print("[DGMARL] Saved to results/baseline_dgmarl.csv")

    ctrl.metrics.save_ev_clearance("results/baseline_dgmarl_ev_clearance.csv")
    print("[DGMARL] EV clearance saved to results/baseline_dgmarl_ev_clearance.csv")

    total_switches = sum(a.switch_count for a in ctrl.agents.values())
    print(f"[DGMARL] Total phase switches: {total_switches}")
    return df


def make_eval_controller(policy_path="results_v2/dgmarl_policy.pt"):
    """Hook for experiments/run_eval.py: a deterministic controller with the
    trained policy loaded; call .step() every DECISION_INTERVAL seconds."""
    ctrl = DGMARLController(deterministic=True, collect_metrics=False)
    ctrl.model.load_state_dict(torch.load(policy_path, map_location="cpu"))
    ctrl.model.eval()
    ctrl.interval = DECISION_INTERVAL
    return ctrl


if __name__ == "__main__":
    import sys
    cfg = sys.argv[1] if len(sys.argv) > 1 else "config/diana_simulation.sumocfg"
    run_dgmarl_baseline("sumo", cfg)
