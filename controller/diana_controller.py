import traci
import sumolib
import numpy as np
import pandas as pd
from collections import defaultdict

# ─────────────────────────────────────
# DIANA SYSTEM CONSTANTS
# ─────────────────────────────────────
ALPHA = 0.7           # EMA smoothing factor
THETA = 0.80          # Congestion threshold
PHI = 0.50            # Downstream capacity threshold
REROUTE_CAP = 0.20    # Max share of candidate vehicles diverted per
                      # interval per agent. (The old comment said "30%"
                      # while the value was 0.20 -- the comment was wrong
                      # and the constant was unused anyway.)

# ── [FIX CO-1] Decentralized offset coordination ──────────────────────
# Diagnosis this addresses, from the 2026-10-09 tidal-demand experiment:
# DIANA lost to SUMO's static program by 2x on asymmetric demand (44.82 s
# vs 22.61 s mean waiting, 5/6 seeds) -- and lost by MORE under asymmetry
# than under symmetric demand, which is the inverse of what an adaptive
# controller should do. The cause is not allocation but coordination. On
# 200 m links, delay is governed less by how each junction splits green
# than by whether successive junctions release platoons IN PHASE. A
# fixed-time plan gives that away implicitly: every signal runs the same
# 90 s rhythm, so a platoon clearing one junction tends to meet green at
# the next. DIANA was purely local -- each agent argmaxed its own pressure
# on its own clock, sharing one-hop STATE but no phase or offset
# information at all, so every independently-timed switch broke the
# rhythm the next agent needed.
#
# The mechanism below forms a green wave from one-hop messages only. When
# an agent is discharging toward a neighbour, it announces the expected
# arrival window of that platoon. The receiving agent biases its own
# decision toward serving that movement when the platoon lands. No
# central coordinator, no global plan, no shared cycle -- so the
# decentralization claim is preserved.
# VERDICT (measured 2026-10-10, 6 seeds): DEFAULT OFF. The mechanism works
# in principle -- on the tidal profile it cut DIANA's mean waiting 44.82 ->
# 37.30 s (+16.8%), peak waiting 217.9 -> 173.7 s, and on two seeds it was
# dramatic (36.95 -> 14.22 s, 50.11 -> 12.62 s, beating fixed-time outright).
# But it fails on two counts that matter more:
#
#   1. The congestion gain is NOT significant (Wilcoxon p = 0.5625) and does
#      not close the gap to fixed-time (37.30 vs 22.61 s, still -65%).
#      Variance stays far too high: sd 22.36 against fixed-time's 7.22, and
#      two of six seeds got substantially WORSE (12.73 -> 47.61 s).
#   2. It degrades emergency-vehicle clearance by 20.7% on matched seeds
#      (87.87 -> 106.07 s, worse on 5/6, p = 0.0938) -- enough to lose the
#      comparison against DGMARL (98.21 s), which is the project's only
#      statistically significant result.
#
# The cause of (2) is structural, not a tuning error: a coordination hold
# keeps a green for a BACKGROUND platoon, competing for exactly the green
# time ECA needs to build an emergency corridor. _coordination_hold() skips
# agents that are themselves in ECA mode, but a NEIGHBOUR holding its green
# for background traffic still obstructs the corridor forming through it.
# Throughput coordination and priority preemption are in direct tension in
# this design.
#
# Kept in the codebase as a measured ablation, and because the fix is
# identifiable: suppress coordination on any agent whose downstream
# neighbour is in ECA mode, i.e. propagate ECA state through the same
# one-hop channel the handoffs use. Not attempted yet.
COORD_ENABLED = False
COORD_GAIN    = 1.20   # weight of the coordination term in phase pressure.
                       # Scaled against phase pressure, which spans about
                       # [-2, 6] (see FIX SW-3), so a full-strength platoon
                       # is worth roughly a fifth of the usable range --
                       # enough to break a near-tie, not enough to
                       # override a genuinely starved cross approach.
COORD_WINDOW  = 8.0    # seconds either side of predicted arrival during
                       # which the bonus/hold applies. Wider than the 3 s
                       # fast-path tick so no arrival is missed between
                       # ticks, narrow enough not to hold a green for a
                       # platoon that is still far away.
COORD_NOMINAL_SPEED = 8.0   # m/s fallback for arrival-time estimation when
                            # the link has no moving traffic to measure.

# [FIX RR-1] Single switch for the rerouting ablation the review asks for.
# Set False to run DIANA signal-only, which is what the paper currently
# describes in Table I.
REROUTE_ENABLED = True
DELTA_T = 30          # Sensing interval in seconds for the main
                      # predict()/decide() control cycle.

# min_green=20s (an IMA attribute, see below) is LESS than
# DELTA_T=30s, meaning every single decide() cycle already
# satisfies the min-green gate for switching. Without a separate
# switching margin, an unconditional "always act on whichever
# direction currently wins" rule (see decide()) can flip which
# phase wins on pure noise every 30s, forever — a bang-bang
# oscillation where neither direction ever gets to actually drain,
# each flip burns time in yellow clearance, and network-wide queues
# compound over the run instead of stabilizing. SWITCH_MARGIN
# requires a challenger to beat the current phase's own pressure by
# a real amount before DIANA pays the cost of switching to it;
# extending the current phase (if it's still winning, or if no
# challenger clears the margin) remains unconditional/free.
SWITCH_MARGIN = 0.15

# An emergency vehicle (speedFactor=1.5, ~22 m/s) crosses a single
# 200m grid edge in ~9-10 seconds — far less than DELTA_T=30s. If
# emergency detection only ran on the same 30s cadence as normal
# control, an EV could enter AND fully leave an intersection's
# detection zone between two samples, so locally_sensed_emergency
# would never register True at any sampled instant for that node.
# That makes the ECA clean-exit path structurally unreachable
# regardless of how correct its logic is — this is NOT the same
# bug as the earlier ECA lock/neighbor-key fixes, it's a sampling
# resolution problem underneath them. See
# DIANANetwork.update_emergency_state() below.
EMERGENCY_SENSE_INTERVAL = 3   # seconds — call update_emergency_state()
                                # this often from the sim loop; ~3-4
                                # samples per edge crossing, well
                                # under DELTA_T

# [FIX SW-2] Maximum green. Section III of the paper states G_max = 45 s and
# baseline_dgmarl.py sets MAX_GREEN = 45.0 with the comment "matches DIANA" --
# but DIANA never enforced any cap. decide() re-extended the winning phase to
# 45 s on every 30 s cycle, so a phase could be held indefinitely as long as
# it kept winning on pressure. Measured on the 2026-10-09 congested run:
# agent B2 held one phase for 1860 s (31 minutes), C1 for 1500 s, A1 for 960 s,
# against fixed-time's 45 s. The cross approaches simply starved, which is why
# DIANA lost to its own do-nothing fixed-time program by 18x. This is the cap
# the paper always claimed to have.
G_MAX = 45            # seconds — hard ceiling on continuous green per phase

# ── [FIX SW-4] DIANA owns the signal ─────────────────────────────────────
# Diagnosis (2026-10-27, seed 42, 1x demand, phase trace of every TLS every
# second): of 1157 phase changes in the hour, SUMO's own static program made
# 806 and DIANA made 351. DIANA only acted on its 30 s decide() tick, and its
# extension test compared against getPhaseDuration() -- the phase's TOTAL
# programmed length, not the time remaining -- so the extension almost never
# fired and the default 42/3/42/3 program kept running underneath. Worse,
# DIANA never noticed when SUMO advanced the ring, so `held` was measured from
# DIANA's own last switch rather than from when the current green actually
# started: 205 greens were cut after only 10-15 s (a forced "max green" on a
# green that had just begun), each costing a yellow. In effect the control
# law under test was "SUMO's fixed plan, chopped at stale moments" -- which
# is why DIANA could never beat that same fixed plan on any demand profile.
#
# With OWN_SIGNAL on, the switching decision runs on the 3 s fast tick:
# every tick the agent reads the true phase, times the green from its real
# start, and either holds it (re-pinning the duration so SUMO can never
# advance it) or ends it through its yellow. min/max green and the hysteresis
# margin are unchanged. predict() and turn advice stay on DELTA_T.
OWN_SIGNAL = True
SHARED_SCALE = True   # [FIX SW-5] put local, predicted and downstream terms
                      # on the same capped scale (see _phase_pressures()).
NORM_DIV = 50.0       # vehicles-per-approach normaliser (2 lanes x 200 m)
NORM_CAP = 3.0        # common cap for every pressure term
MIN_GREEN = 20.0      # seconds -- the paper's minimum green
ECA_VIA_YELLOW = True # [FIX ECA-4] ECA reaches the EV phase through yellow
ECA_ENABLED = True    # ablation switch: False disables emergency preemption

# [FIX PH-1] Which approaches each phase serves is READ FROM THE SIGNAL PLAN,
# not assumed. Every earlier version hard-coded "phase 0 = N/S, phase 2 = E/W"
# for all five signals. Reading diana_network.net.xml through
# getControlledLinks() shows that is true only at A1, B1 and C1: at B0 and B2,
# phase 0 serves the E/W approaches and phase 2 the N/S approach -- the map
# was inverted -- and at the four T-junctions phase 2 also releases part of
# the opposing approach. DIANA therefore served the wrong approaches at two
# of five signals whenever it acted on pressure (trace at B0, seed 42: with
# "E/W" pressure 1.7 against -0.6 it held phase 2 for 79 s while the
# eastbound A0B0 queue grew from 8 to 21 halted vehicles; it drained only
# when phase 0 came round). Phase pressure is now the sum over the
# approaches a phase actually releases, weighted by the share of that
# approach's movements it releases -- the paper's sum over l in L(p).
PHASE_MAP_FROM_PROGRAM = True
# [FIX SENSE-1] getControlledLanes() lists a lane once PER MOVEMENT it feeds
# (B1B0_1 appears three times at B0), so sense() counted multi-movement lanes
# two or three times over. Count each lane once.
DEDUP_LANES = True

# [FIX ECA-5] Who preempts, and for which approach.
# Measured 2026-10-27 (seed 42, 1x): 22 of 23 ECA episodes ended by the 45 s
# timeout, 1 by clean exit. Two causes:
#  (a) the junction an EV is actually approaching never preempted for it
#      unless an upstream neighbour had happened to warn it -- its own camera
#      detection only fed the propagation, never its own signal;
#  (b) the warning went to the neighbour STRAIGHT AHEAD in the EV's current
#      direction of travel. On this grid most EV trips turn, so the warned
#      junction held a green for an EV that never came, for the full 45 s.
# ECA_LOCAL: a signalised junction that detects an EV on its own approach
# preempts for that approach immediately.
# ECA_ROUTE_AWARE: the one-hop warning goes to the junction at the end of the
# EV's NEXT link (its turn intent, as an emergency vehicle broadcasts it or a
# camera reads it from lane/indicator), for the approach that link arrives on.
# Still exactly one recipient, never a broadcast.
ECA_LOCAL = True
ECA_ROUTE_AWARE = False   # measured 2026-10-27 over 6 tuning seeds: warning the
                          # route-correct junction held its green ~20 s early
                          # and cost more delay than it saved EV time; the
                          # straight-ahead warning plus local preemption was
                          # better on both. Kept as an ablation.
ECA_PROPAGATE = True  # ablation: False = local preemption only, no warning
REROUTE_FIX = True    # [FIX RR-2] False restores the old (self-cancelling) advice
# Ablation switch for the "prediction" in the paper's title. False removes
# both uses of the EMA: the upstream-informed demand term in phase pressure
# (effective demand becomes the local queue alone) and the smoothed
# downstream-load trigger for turn advice (it reacts to the current load).
PREDICT_ENABLED = True
# [FIX PR-1] How the upstream forecast enters effective demand.
#   "max"     : effective = max(local, EMA of the upstream neighbour's whole
#               queue in that direction), updated every DELTA_T. This is the
#               original design. It counts every vehicle queued upstream as
#               if it had already arrived, including vehicles held at a red
#               light there, so on larger grids, where most approaches have a
#               queued upstream neighbour, it gives green to traffic that is
#               not coming yet (measured 2026-12: +9.2% delay on 8x8).
#   "arrival" : effective = local + PRED_GAIN x EMA of the traffic the
#               upstream neighbour is releasing toward this junction now
#               (its queue in that direction times the share of that
#               approach its current green serves), updated every fast
#               tick. Only traffic that is actually on its way counts, and
#               it adds to the local queue instead of replacing it.
# Selected 2026-12 on tuning seeds 1-5 only (3x3 normal and tidal, 5x5):
# arrival mode with gain 1.0 had the lowest delay relative to no prediction
# averaged over the three (0.93 of it), against 1.00 for "max" and 0.95 for
# gain 0.25. Evaluation seeds were not used.
PREDICT_MODE = "arrival"
PRED_GAIN = 1.0
# Ablation switch for the downstream-load term of phase pressure. False makes
# effective pressure = upstream demand alone (longest-queue control), which
# removes the mechanism by which an agent withholds green from movements
# feeding a link that is already full (e.g. one slowed by an incident).
DOWNSTREAM_ENABLED = True

# [FIX RR-3] Travel-time-based predictive turn advice.
# The load trigger (RR-1) fires when the next link holds > PHI*50 weighted
# vehicles. Measured 2026-10-27 with an incident (A1->B1 crawling at 2 m/s,
# seed 31): it fired ONCE in an hour -- slow traffic past an incident is
# sparse, not dense, so a vehicle count never sees it. What a driver cares
# about is how long the next link will take. Each junction's camera measures
# the mean speed of vehicles on its own approach links and reports it one
# hop upstream, so every agent knows, for each of its outgoing links, the
# current travel-time ratio r = tt / tt_free. The agent keeps a smoothed
# forecast of r (EMA with trend) and, when the forecast for a link exceeds
# REROUTE_TT_TRIGGER, advises a capped share of vehicles about to enter it
# to take another outgoing link -- but only if the estimated time to their
# destination via that link (forecast on the first hop, free-flow after)
# beats the original by REROUTE_MIN_GAIN.
# VERDICT (tuning seeds 1-3, 2026-10-27): both travel-time variants HURT.
#   absolute trigger: 248-309 advisories/h, incident delay 84-108 s vs
#     69-96 s with rerouting off;
#   + per-link anomaly baseline (RR-3b): still 111-135 advisories/h with NO
#     incident, and seed 1 tipped into gridlock (277 s).
# Signal-cycle swings in link travel time are too large to separate from an
# incident with a local threshold on this grid. Default stays on the RR-1
# load trigger (the configuration evaluated on 20 seeds); RR-3 is kept as a
# documented negative ablation.
REROUTE_MODE = "load"           # "load" = RR-1 trigger, "traveltime" = RR-3
REROUTE_TT_TRIGGER = 2.0        # forecast travel time >= 2x free flow
# [FIX RR-3b] ...AND >= REROUTE_ANOMALY x that link's OWN normal. Measured
# with the absolute trigger alone (seed 1, incident run): 255 advisories
# spread across the whole hour, most of them on links nowhere near the
# incident (B0B1, B1A1, C1B1) and before it began. On any link that ends at
# a signal, vehicles held at red make tt/tt_free >= 2 in ordinary operation,
# so an absolute threshold cannot tell a red light from an incident.
# Each agent therefore keeps a slow baseline of r per outgoing link
# (REROUTE_BASELINE_ALPHA per 30 s cycle, ~10 min memory, frozen while the
# link is flagged so an incident does not become the new normal) and only
# treats a link as abnormal when the forecast exceeds that baseline by
# REROUTE_ANOMALY.
REROUTE_ANOMALY = 2.0
REROUTE_BASELINE_ALPHA = 0.95
REROUTE_WARMUP = 600            # s before the baseline is trusted
REROUTE_MIN_GAIN = 0.10         # alternative must be >= 10% faster
REROUTE_INTERVAL_FAST = False   # issue advice on the 3 s tick instead of 30 s

# [FIX ECA-2] Hard expiry for an ECA episode. Was a bare 45 inlined in
# _handle_eca_mode(); hoisted because the phase-pin duration is now derived
# from it and the two must not drift apart.
ECA_MAX_DURATION = 45          # seconds

# [FIX ECA-2] How long to pin a commanded ECA phase per poll. Previously a
# flat 60s -- LONGER than ECA_MAX_DURATION -- re-applied every
# EMERGENCY_SENSE_INTERVAL, so the final pin before an ECA exit held the
# phase for a further 60s AFTER the episode ended. A node could hold one
# phase ~105s, which starved cross approaches and gridlocked the grid
# (124 phase switches in 3600s across 5 signals; B0 switched 8 times).
# Re-pinning in small increments keeps the green held for as long as ECA is
# genuinely active and releases it within one increment of the exit.
ECA_PHASE_PIN = EMERGENCY_SENSE_INTERVAL + 2   # seconds

# Vehicle type weights
VEHICLE_WEIGHTS = {
    "emergency": 10,
    "transit":   3,
    "standard":  1,
    "default":   1
}

# Only these intersections have controllable traffic lights
TLS_NODES = {"A1", "B0", "B1", "B2", "C1"}

# Priority intersections — no signals, vehicles yield
PRIORITY_NODES = {"A0", "A2", "C0", "C2"}

# Confirmed edge map — used for direction estimation
# Maps (from_node, to_node) → direction label
EDGE_DIRECTION_MAP = {
    ("A0", "A1"): "S",   # moving south along A column
    ("A1", "A2"): "S",
    ("A2", "A1"): "N",
    ("A1", "A0"): "N",
    ("B0", "B1"): "S",
    ("B1", "B2"): "S",
    ("B2", "B1"): "N",
    ("B1", "B0"): "N",
    ("C0", "C1"): "S",
    ("C1", "C2"): "S",
    ("C2", "C1"): "N",
    ("C1", "C0"): "N",
    ("A0", "B0"): "E",   # moving east along row 0
    ("B0", "C0"): "E",
    ("C0", "B0"): "W",
    ("B0", "A0"): "W",
    ("A1", "B1"): "E",
    ("B1", "C1"): "E",
    ("C1", "B1"): "W",
    ("B1", "A1"): "W",
    ("A2", "B2"): "E",
    ("B2", "C2"): "E",
    ("C2", "B2"): "W",
    ("B2", "A2"): "W",
}

# Grid extent used by get_directional_neighbor(). The paper network is 3x3;
# controller/grid_topology.py resets these (and TLS_NODES,
# PRIORITY_NODES, EDGE_DIRECTION_MAP) for the larger-grid experiments.
GRID_COLS = ["A", "B", "C"]
GRID_ROWS = 3

def _parse_node(node_id):
    """Split a node ID like 'B1' into (column, row)."""
    col = node_id[0]        # 'A', 'B', 'C', ...
    row = int(node_id[1:])  # 0, 1, 2, ...
    return col, row

def get_directional_neighbor(node_id, direction, all_nodes):
    """
    Return the single neighbor ID in the given compass
    direction from node_id, or None if it doesn't exist.

    Grid convention (confirmed from edge map):
        columns A < B < C run West -> East
        rows    0 < 1 < 2 run North -> South
    """
    col, row = _parse_node(node_id)
    col_order = GRID_COLS
    col_idx = col_order.index(col)

    if direction == "N":
        target_row, target_col_idx = row - 1, col_idx
    elif direction == "S":
        target_row, target_col_idx = row + 1, col_idx
    elif direction == "W":
        target_row, target_col_idx = row, col_idx - 1
    elif direction == "E":
        target_row, target_col_idx = row, col_idx + 1
    else:
        return None

    if not (0 <= target_row < GRID_ROWS) or not (0 <= target_col_idx < len(col_order)):
        return None

    target_id = f"{col_order[target_col_idx]}{target_row}"
    return target_id if target_id in all_nodes else None

# ─────────────────────────────────────
# IMA CLASS — one per intersection
# ─────────────────────────────────────
class IMA:
    def __init__(self, intersection_id, neighbor_ids, all_node_ids=None):
        self.id = intersection_id
        self.neighbors = neighbor_ids
        # Full grid node list, needed to resolve a compass direction
        # (N/S/E/W) to the real neighbor ID via get_directional_neighbor().
        # Without this, _get_upstream_score()/_get_downstream_load()
        # have no way to look up real data in self.neighbor_scores,
        # which is keyed by real node IDs (e.g. "A0"), not compass
        # labels.
        self.all_node_ids = list(all_node_ids) if all_node_ids else []

        self.has_tls = intersection_id in TLS_NODES
        self.controlled_tls = intersection_id if self.has_tls else None

        self.weighted_queue   = defaultdict(float)
        self.congestion_score = defaultdict(float)
        self.arrival_ema      = defaultdict(float)   # [FIX PR-1]
        # [FIX RR-1] per-direction EMA of the DOWNSTREAM neighbour's load;
        # the predictive trigger for turn advice. See predict().
        self.downstream_load_ema = defaultdict(float)
        self.reroute_count       = 0    # cumulative, for the ablation
        self._valid_edges        = None # lazily cached traci edge id set
        # [FIX CO-1] Inbound platoon handoffs announced by upstream
        # neighbours: direction the platoon will arrive ON -> dict with
        # 'eta', 'size', 'from'. One entry per direction; a fresher
        # announcement for the same direction replaces the older one.
        self.handoff_in    = {}
        self.coord_holds   = 0    # counters for the ablation
        self.coord_assists = 0
        self.neighbor_scores  = {}
        self.emergency_flag   = False
        self.ev_trajectory    = None
        self.in_eca_mode      = False
        self.eca_entered_at   = None   # sim time ECA mode was triggered
        self.ev_seen_locally  = False  # True once THIS node's own cameras
                                        # have confirmed the EV actually
                                        # arrived (vs. just being warned
                                        # by an upstream neighbor)

        # ── NEW: minimum green time enforcement ──
        self.current_controlled_phase = None   # which phase DIANA last set
        self.last_switch_time         = 0.0    # sim time of last phase switch
        self.min_green                = MIN_GREEN   # seconds — hard floor
        # [FIX SW-4] true phase tracking, read from SUMO every fast tick
        self._seen_phase   = None
        self.green_start   = 0.0
        self.n_switch_own  = 0
        self._service      = None   # [FIX PH-1] phase -> {direction: share}

        self.locally_sensed_emergency  = False
        self.locally_sensed_trajectory = None
        self.locally_sensed_ev_id      = None

        # ── ECA state tracking ──
        # eca_entered_at: sim time this ECA session started (hard
        #   expiry safeguard reference point)
        # ev_seen_locally: becomes True once this agent's OWN
        #   cameras have actually detected the EV (confirming
        #   arrival). Only after that can absence of local
        #   detection be trusted as "the EV has cleared" — before
        #   arrival, absence just means it hasn't gotten here yet.
        self.eca_entered_at = None
        self.ev_seen_locally = False

        self.log = []

    def sense(self):
        """
        Read lane data from SUMO via TraCI — camera/CV simulation.

        IMPORTANT: this only sets self.locally_sensed_emergency,
        based on what THIS intersection's own cameras/detectors
        see. It never touches self.emergency_flag or
        self.in_eca_mode directly — those are managed exclusively
        by enter_eca_mode() / _handle_eca_mode() so that a
        propagated ECA state from a neighbor cannot be silently
        overwritten or re-extended by this method later in the
        same simulation cycle.
        """
        self.weighted_queue = defaultdict(float)
        detected_emergency  = False
        detected_trajectory = None
        detected_ev_id      = None

        if self.has_tls:
            # ── TLS intersection: use traffic light lane list ──
            try:
                lanes = traci.trafficlight.getControlledLanes(self.id)
            except traci.exceptions.TraCIException:
                lanes = []

            if DEDUP_LANES:
                lanes = list(dict.fromkeys(lanes))   # [FIX SENSE-1]
            for lane_id in lanes:
                if lane_id.startswith(":"):
                    continue   # skip internal junction lanes

                vehicles = traci.lane.getLastStepVehicleIDs(lane_id)
                lane_score = 0.0

                for veh_id in vehicles:
                    vtype = traci.vehicle.getTypeID(veh_id)
                    if "emergency" in vtype:
                        w = VEHICLE_WEIGHTS["emergency"]
                        detected_emergency = True
                        detected_trajectory = self._get_lane_direction(lane_id)
                        detected_ev_id = veh_id
                    elif "transit" in vtype:
                        w = VEHICLE_WEIGHTS["transit"]
                    else:
                        w = VEHICLE_WEIGHTS["standard"]
                    lane_score += w

                direction = self._get_lane_direction(lane_id)
                if direction != "unknown":
                    self.weighted_queue[direction] += lane_score

        else:
            # ── Priority intersection: read incoming edges directly ──
            try:
                all_lanes = traci.lane.getIDList()
            except traci.exceptions.TraCIException:
                all_lanes = []

            for lane_id in all_lanes:
                if lane_id.startswith(":"):
                    continue

                edge_id = lane_id.rsplit("_", 1)[0]
                try:
                    if len(edge_id) == 4 and edge_id[2:] == self.id:
                        vehicles = traci.lane.getLastStepVehicleIDs(lane_id)
                        lane_score = 0.0

                        for veh_id in vehicles:
                            vtype = traci.vehicle.getTypeID(veh_id)
                            if "emergency" in vtype:
                                w = VEHICLE_WEIGHTS["emergency"]
                                detected_emergency = True
                                detected_trajectory = self._get_lane_direction(lane_id)
                                detected_ev_id = veh_id
                            elif "transit" in vtype:
                                w = VEHICLE_WEIGHTS["transit"]
                            else:
                                w = VEHICLE_WEIGHTS["standard"]
                            lane_score += w

                        direction = self._get_lane_direction(lane_id)
                        if direction != "unknown":
                            self.weighted_queue[direction] += lane_score

                except traci.exceptions.TraCIException:
                    continue

        # Guard against malformed detections — if we saw an
        # emergency vehicle but couldn't resolve its direction,
        # do not report it as a usable detection at all
        if detected_emergency and detected_trajectory is None:
            detected_emergency = False

        # ── Store ONLY the locally sensed result ──
        # This never overwrites self.emergency_flag or
        # self.in_eca_mode — those belong to the ECA propagation
        # state machine and are updated independently.
        self.locally_sensed_emergency = detected_emergency
        if detected_emergency:
            self.locally_sensed_trajectory = detected_trajectory
            self.locally_sensed_ev_id      = detected_ev_id

    def _get_lane_direction(self, lane_id):
        """
        Determine traffic direction from lane ID.
        Lane IDs in SUMO follow the pattern EdgeID_laneIndex
        e.g. A0A1_0 means lane 0 of edge A0→A1.
        We extract the edge ID and look up its direction.
        """
        try:
            # Lane ID format: "EdgeID_laneNumber"
            edge_id = lane_id.rsplit("_", 1)[0]

            # Skip internal junction lanes
            if edge_id.startswith(":"):
                return "unknown"

            # Edge ID format matches our map keys e.g. "A0A1"
            # Extract from/to nodes: first 2 chars and last 2 chars
            if len(edge_id) == 4:
                from_node = edge_id[:2]
                to_node   = edge_id[2:]
                direction = EDGE_DIRECTION_MAP.get(
                    (from_node, to_node), "unknown"
                )
                return direction

            return "unknown"

        except Exception:
            return "unknown"

    def receive_neighbor_state(self, neighbor_id, scores, cascaded=None,
                               released=None):
        """Receive state packet from neighboring IMA."""
        self.neighbor_scores[neighbor_id] = {
            "scores": scores,
            "cascaded": cascaded,  # 2-hop summary
            "released": released,  # [FIX PR-1]
        }

    def predict(self):
        """
        EMA Congestion Predictor.
        C(i,d,t+1) = α·C(i,d,t) + (1−α)·W(N_up(i,d), d, t)
        Uses UPSTREAM neighbor's score as incoming pressure estimate.
        """
        for direction, local_score in self.weighted_queue.items():
            # Get upstream neighbor score for this direction
            upstream_score = self._get_upstream_score(direction)

            # EMA update
            prev = self.congestion_score.get(direction, 0.0)
            self.congestion_score[direction] = (
                ALPHA * prev +
                (1 - ALPHA) * upstream_score
            )

        # [FIX RR-1] Second EMA, over the DOWNSTREAM neighbour's load, used
        # as the rerouting trigger. The neighbour broadcast in
        # get_state_packet() carries weighted_queue -- the neighbour's state
        # right now -- so _get_downstream_load() on its own is a reactive
        # signal. Smoothing it here gives each agent a local forecast of
        # where the link it feeds is HEADING, which is what the rerouting
        # decision needs and what separates it from the CCRGS-style
        # baseline, which diverts on instantaneous occupancy. On this
        # network that reactive rule is a net negative (7.38 s against
        # fixed-time's 5.44 s), so the distinction is the contribution, not
        # a detail.
        for d in ("N", "S", "E", "W"):
            cur  = self._get_downstream_load(d)
            if not PREDICT_ENABLED:
                self.downstream_load_ema[d] = cur
                continue
            prev = self.downstream_load_ema.get(d, cur)
            self.downstream_load_ema[d] = (
                ALPHA * prev + (1 - ALPHA) * cur
            )

    def _get_upstream_score(self, direction):
        """
        Retrieve weighted queue score from the upstream
        neighbor feeding traffic into this intersection
        from the given direction.

        BUG FIX: this previously built a symbolic key like
        "south_neighbor" and looked it up in self.neighbor_scores,
        which is keyed by real node IDs (e.g. "A0") set in
        receive_neighbor_state(). That lookup could never match,
        so this always fell through to the 0.0 default — the EMA
        predictor's neighbor term was silently inert. The compass
        direction each queue-direction implies was already
        correct (verified against EDGE_DIRECTION_MAP); only the
        lookup mechanism was broken. Traffic queued as direction
        "S" (moving south) arrives FROM the node to the North, so
        its upstream neighbor is found via compass direction "N",
        and so on for the other three.
        """
        # direction (queue's direction of travel) -> compass
        # direction of the upstream neighbor supplying that traffic
        upstream_compass = {"N": "S", "S": "N", "E": "W", "W": "E"}
        compass = upstream_compass.get(direction)
        if compass is None:
            return 0.0

        upstream_id = get_directional_neighbor(self.id, compass, self.all_node_ids)

        if upstream_id and upstream_id in self.neighbor_scores:
            neighbor_data = self.neighbor_scores[upstream_id]
            scores = neighbor_data.get("scores", {})
            raw = scores.get(direction, 0.0)
            if SHARED_SCALE:
                return min(raw / NORM_DIV, NORM_CAP)
            return min(raw / 50.0, 1.0)

        return 0.0  # no upstream data available (edge of grid, or not yet received)

    def decide(self):
        """
        Max-pressure inspired signal control decision.

        Instead of reacting to congestion after it forms,
        DIANA computes a pressure differential for each
        direction and gives green time to whichever direction
        has the highest unmet demand.

        This prevents the oscillation deadlock caused by
        reactive green extension.

        Emergency vehicles always take priority — ECA mode
        overrides everything.

        BUG FIX #1 — predict() was dead computation: it computes
        self.congestion_score every cycle via the EMA formula
        (blending decayed history with the upstream neighbor's
        current load), but decide() previously never read
        self.congestion_score at all — only the raw instantaneous
        self.weighted_queue. That means DIANA's actual claimed
        differentiator (predictive, upstream-aware control) had
        zero effect on any real signal decision; behavior was
        pure reactive local-queue control the whole time. Fixed
        by taking the max of the raw local reading and the EMA
        prediction per direction — DIANA now reacts to whichever
        signal is more urgent: what's already queued, or what
        the EMA predicts is about to arrive from upstream.

        BUG FIX #2 — decide() previously did nothing at all
        (no phase switch, no green extension) whenever
        max_pressure didn't exceed a 0.15 threshold. Compared
        against baseline_max_pressure.py's actual MaxPressureController,
        which acts (extends or switches) on literally every
        control tick regardless of pressure magnitude, this
        threshold meant DIANA was silently ceding control to
        whatever static phase program SUMO auto-assigned for
        long stretches whenever traffic was moderate rather than
        severely congested.

        REGRESSION FROM THE FIRST ATTEMPT AT BUG FIX #2, now also
        fixed: simply removing the 0.15 threshold and always
        switching to the raw argmax direction caused a much worse
        problem. min_green=20s is LESS than DELTA_T=30s, so every
        single decide() cycle already satisfies the min-green gate
        — meaning DIANA would switch phases on ANY noise-level
        pressure difference, every 30s, forever, with neither
        direction ever winning by enough to actually hold and
        drain. That produced compounding network-wide gridlock
        (queue length climbing for the entire run instead of
        stabilizing) confirmed against real results. Fixed with
        hysteresis: extending the current phase is still always
        safe and unconditional (matches the baseline's own
        behavior), but SWITCHING away from the current phase now
        requires the challenger to beat the current phase's own
        pressure by SWITCH_MARGIN, not just be numerically largest.
        This is the standard fix for bang-bang oscillation in
        threshold-driven controllers — DIANA still reacts to real
        demand shifts, it just no longer chases noise.
        """
        if self.in_eca_mode:
            self._handle_eca_mode()
            return

        if not self.has_tls:
            return

        # [FIX SW-4] With OWN_SIGNAL the switching decision lives in
        # control_tick() on the fast path; the DELTA_T cycle only predicts
        # and issues turn advice.
        if OWN_SIGNAL:
            return

        # Find direction with highest weighted queue pressure
        if not self.weighted_queue:
            return

        # Compute pressure = max(local queue, EMA-predicted
        # upstream-informed demand) − downstream queue
        pressures = {}
        for direction, local_score in self.weighted_queue.items():
            downstream_load = self._get_downstream_load(direction)
            # BUG FIX — see _get_upstream_score() for the full
            # diagnosis: min(local_score/50.0, 1.0) saturated at a
            # hard ceiling once a queue got genuinely bad, making
            # DIANA unable to tell "congested" from "gridlocked."
            # Confirmed directly from diana_agent_logs.csv: this was
            # the reason a single phase could get stuck serving one
            # direction for 2800+ consecutive seconds. No cap here —
            # true starvation severity must keep growing the signal.
            local_norm = min(local_score / 50.0, 3.0)
            predicted_norm = self.congestion_score.get(direction, 0.0)
            # Effective demand: react to whichever is more urgent —
            # what's already queued locally, or what the EMA
            # predicts is about to arrive from the upstream neighbor.
            effective_demand = max(local_norm, predicted_norm)
            pressures[direction] = effective_demand - downstream_load

        if not pressures:
            return

        # ── [FIX SW-3] Phase-level pressure, not per-direction max ──
        #
        # A signal phase serves BOTH of its opposing approaches at once:
        # phase 0 gives green to N and S together, phase 2 to E and W. The
        # value of selecting a phase is therefore the pressure it discharges
        # in TOTAL, i.e. the SUM over the directions it serves -- which is
        # exactly the formulation in the paper,
        #     Pressure_i(p) = sum over l in L(p) of (q_l^up - q_l^down).
        #
        # The previous code took max() over the four individual directions
        # and treated that single direction's pressure as the phase's value.
        # That picks the wrong phase whenever demand is spread rather than
        # concentrated: with N=2.0, S=0.1, E=1.5, W=1.4 the old rule chose
        # phase 0 (its max, 2.0) even though phase 2 serves 2.9 against
        # phase 0's 2.1 -- 38% more pressure discharged by the alternative.
        # Under distributed demand, which is the normal case on a grid, this
        # systematically favours whichever single approach is worst over
        # whichever phase would actually clear the most traffic.
        #
        # The code was not implementing the formulation the paper states.
        phase_pressure = {
            0: pressures.get("N", 0.0) + pressures.get("S", 0.0),
            2: pressures.get("E", 0.0) + pressures.get("W", 0.0),
        }

        # [FIX CO-1] Fold in the coordination term so an arriving platoon
        # can win the argmax -- this is the anticipatory half of the green
        # wave, the hold in _coordination_hold() being the reactive half.
        # Added to the phase TOTAL, on the same scale as pressure, so it
        # competes with demand rather than overriding it: a starved cross
        # approach whose pressure exceeds the bonus still wins.
        coord = self._coordination_bonus()
        if coord:
            phase_pressure[0] += coord.get("N", 0.0) + coord.get("S", 0.0)
            phase_pressure[2] += coord.get("E", 0.0) + coord.get("W", 0.0)
            self.coord_assists += 1
        target_phase_for_max = max(phase_pressure, key=phase_pressure.get)
        max_pressure = phase_pressure[target_phase_for_max]

        # Representative direction within the winning phase -- used only for
        # the phase mapping and the log record; the DECISION above is made on
        # the phase total.
        _winning = ("N", "S") if target_phase_for_max == 0 else ("E", "W")
        _avail = [d for d in _winning if d in pressures]
        max_direction = (max(_avail, key=pressures.get) if _avail
                         else _winning[0])

        # ── Hysteresis gate ──
        # Figure out which phase is currently active and the best
        # pressure among directions THAT phase already serves, so
        # we compare the challenger against a like-for-like
        # baseline rather than switching on raw magnitude alone.
        try:
            cur_phase = traci.trafficlight.getPhase(self.controlled_tls)
        except traci.exceptions.TraCIException:
            cur_phase = None

        if cur_phase in (1, 3):
            return  # never interrupt yellow/clearance

        # [FIX SW-3] The incumbent is also valued as a phase total, so the
        # hysteresis margin compares like with like. Previously the
        # challenger's single-direction max was compared against the
        # incumbent's single-direction max, which is not a comparison
        # between the two available actions at all.
        if cur_phase in (0, 2):
            current_phase_pressure = phase_pressure[cur_phase]
            _cur_dirs = ("N", "S") if cur_phase == 0 else ("E", "W")
            _cur_avail = [d for d in _cur_dirs if d in pressures]
            current_phase_direction = (
                max(_cur_avail, key=pressures.get) if _cur_avail else None
            )
        else:
            current_phase_pressure = None
            current_phase_direction = None

        if (current_phase_direction is not None
                and target_phase_for_max != cur_phase):
            margin = max_pressure - current_phase_pressure
            if margin < SWITCH_MARGIN:
                # Not enough of an edge to justify a switch — stay
                # on the current phase and extend it using its own
                # best-served direction instead of chasing noise.
                self._apply_max_pressure_phase(
                    current_phase_direction, current_phase_pressure
                )
                return

        # Either already on the winning phase, or the challenger
        # cleared the margin — act on the true max-pressure direction.
        self._apply_max_pressure_phase(max_direction, max_pressure)

    def _apply_max_pressure_phase(self, direction, pressure):
        """
        Apply signal phase for the highest-pressure direction,
        with minimum green time enforcement.

        Key fix: DIANA will NOT switch to a different phase
        unless the currently active phase has already held
        green for at least self.min_green seconds. This
        prevents excessive phase toggling under high pressure
        fluctuation, which wastes capacity in yellow clearance
        intervals and causes cascading gridlock.

        If the target phase is the SAME as the currently
        controlled phase, DIANA simply extends the green
        duration without triggering a new transition — this
        is free (no yellow cost) and always safe.
        """
        try:
            cur_phase = traci.trafficlight.getPhase(
                self.controlled_tls
            )
            sim_time  = traci.simulation.getTime()

            # Map direction to target phase
            if direction in ("N", "S"):
                target_phase = 0
            elif direction in ("E", "W"):
                logic    = traci.trafficlight.getAllProgramLogics(
                    self.controlled_tls
                )
                n_phases = len(logic[0].phases) if logic else 4
                target_phase = 2 if n_phases > 2 else 0
            else:
                return

            # Never interrupt a yellow/clearance phase
            if cur_phase in (1, 3):
                return

            # Scale green duration with pressure — floored at DELTA_T.
            #
            # ROOT CAUSE FOUND from diana_agent_logs.csv: the old
            # floor here was 25s, which is LESS than DELTA_T=30s
            # (the decide() cadence). Whenever pressure was moderate
            # (the majority of cycles — most switch-time pressures
            # were well under 0.4), DIANA's commanded phase duration
            # expired ~5s before its NEXT decide() call. In that gap,
            # SUMO's own auto-generated default TLS program (from
            # netgenerate --tls.guess=true) took over and advanced
            # to ITS OWN next phase — for agent A1 this was
            # consistently phase 2, every single cycle, confirmed by
            # phase_switched events showing an unbroken 2.0->0.0
            # transition (never the reverse) at ~30s intervals from
            # t=60 all the way to t=3600, including at the very start
            # before any real congestion existed. DIANA wasn't
            # oscillating on its own judgment — it was correcting a
            # phase that something else kept silently resetting out
            # from under it, every cycle, all run. Flooring the
            # duration at DELTA_T means a commanded phase can never
            # expire before DIANA's own next check, closing that gap.
            # [FIX SW-3] Thresholds rescaled for the phase SUM. The old
            # 0.70 / 0.40 were set when `pressure` was a single direction on
            # a roughly [0,1] free-flow scale; on the congested run the
            # single-direction value already spanned -0.14 to 3.0 with a
            # median of 1.44, so 76% of decisions hit the top branch and the
            # three-tier function had collapsed to one tier. Summing two
            # directions roughly doubles the range again: per-direction
            # pressure is bounded by [-1, 3] (local_norm caps at 3.0,
            # downstream_load is in [0,1]), so a phase total lies in [-2, 6].
            # These thresholds put the tiers back near the distribution's
            # upper third and middle third.
            if pressure > 2.00:
                green_duration = G_MAX
            elif pressure > 1.00:
                green_duration = 35
            else:
                # DELTA_T + small buffer, not DELTA_T exactly — avoids
                # an edge-case race where the old duration could hit
                # zero at precisely the same instant the next
                # decide() call lands, still leaving a razor-thin gap.
                green_duration = DELTA_T + 5

            is_same_phase = (target_phase == cur_phase)

            if is_same_phase:
                # ── [FIX SW-2] Max-green starvation guard ──
                # Checked BEFORE the extension below, because the extension
                # is what made the hold unbounded: it re-upped the duration
                # to 45 s on every 30 s cycle for as long as this direction
                # kept winning on pressure. Under congestion the winning
                # direction's own queue keeps its pressure highest, so it
                # won every cycle and the cross approach never ran.
                held = sim_time - self.last_switch_time
                if held >= G_MAX:
                    self._advance_through_yellow(cur_phase)
                    self.current_controlled_phase = None
                    self.last_switch_time         = sim_time
                    self.log.append({
                        "time":      sim_time,
                        "event":     "phase_forced_max_green",
                        "direction": direction,
                        "pressure":  round(pressure, 3),
                        "phase":     cur_phase,
                        "held_s":    round(held, 1)
                    })
                    return

                # ── Free case: no transition needed ──
                # Only extend if requested duration exceeds
                # what is already scheduled — avoids resetting
                # the timer pointlessly every interval
                remaining = traci.trafficlight.getPhaseDuration(
                    self.controlled_tls
                )
                # [FIX SW-2] Never extend past the G_MAX allowance. Without
                # this clamp an extension granted at held=30 s would schedule
                # 45 s MORE, running the phase to 75 s before the next cycle's
                # guard could catch it -- the guard alone would still permit a
                # one-interval overshoot on every hold.
                green_duration = min(green_duration, G_MAX - held)
                if green_duration > remaining:
                    traci.trafficlight.setPhaseDuration(
                        self.controlled_tls, green_duration
                    )
                self.current_controlled_phase = target_phase

                self.log.append({
                    "time":           sim_time,
                    "event":          "green_extended_same_phase",
                    "direction":      direction,
                    "pressure":       round(pressure, 3),
                    "phase":          target_phase
                })
                return

            # ── Different phase requested — check min green ──
            time_since_switch = sim_time - self.last_switch_time

            if time_since_switch < self.min_green:
                # Not allowed to switch yet — let current
                # phase continue, log the deferral
                self.log.append({
                    "time":               sim_time,
                    "event":              "switch_deferred_min_green",
                    "requested_direction": direction,
                    "pressure":           round(pressure, 3),
                    "time_since_switch":  round(time_since_switch, 1)
                })
                return

            # ── Minimum green satisfied — switch THROUGH the yellow ──
            #
            # [FIX SW-1] This was previously
            #     setPhase(controlled_tls, target_phase)
            # where target_phase is a GREEN (0 or 2). That jumps straight
            # from one green to the opposite green and SKIPS the yellow
            # clearance phase entirely, so every vehicle already committed
            # into the junction is shown an instant red. SUMO logs
            #     "performs emergency braking ... because of a red traffic
            #      light"
            # and those vehicles stop dead inside the intersection box,
            # blocking the conflicting movement that was just given green.
            # Each of DIANA's 180 switches did this once per intersection.
            #
            # The programs in diana_network.net.xml are the standard 4-phase
            # ring: 0 = NS green (42 s), 1 = yellow (3 s), 2 = EW green
            # (42 s), 3 = yellow (3 s). Advancing to (cur_phase + 1)
            # therefore selects the correct yellow for whichever green is
            # currently showing, and SUMO's own ring then rolls on to the
            # opposite green by itself.
            #
            # This is the same transition baseline_dgmarl.py already used --
            # see the comment block at its switch site. DIANA was the only
            # controller in the study skipping clearance.
            #
            # green_duration is deliberately no longer applied at the moment
            # of switching: the green that follows the yellow starts on the
            # program's own duration, and the same-phase branch above extends
            # it on the next cycle if pressure warrants.
            yellow_phase = self._advance_through_yellow(cur_phase)

            self.current_controlled_phase = target_phase
            self.last_switch_time         = sim_time

            self.log.append({
                "time":           sim_time,
                "event":          "phase_switched",
                "direction":      direction,
                "pressure":       round(pressure, 3),
                "from_phase":     cur_phase,
                "to_phase":       target_phase,
                "via_yellow":     yellow_phase,
                "green_duration": green_duration
            })

        except traci.exceptions.TraCIException as e:
            print(f"[IMA-{self.id}] Signal control error: {e}")

    # ── [FIX SW-4/SW-5] Phase pressure and the owned switching law ──────
    def _phase_pressures(self):
        """
        Per-direction and per-phase pressure, as in the paper:
            Pressure(p) = sum over directions served by p of
                          (effective upstream demand - downstream load)
        effective demand = max(local queue, EMA prediction from upstream).
        With SHARED_SCALE every term is vehicles/NORM_DIV capped at
        NORM_CAP, so local, predicted and downstream terms are comparable.
        Previously local capped at 3.0 while downstream capped at 1.0, so the
        downstream term could never offset a long local queue and the rule
        behaved as longest-queue-first rather than max-pressure.
        """
        pressures = {}
        for direction in ("N", "S", "E", "W"):
            local_score = self.weighted_queue.get(direction, 0.0)
            if SHARED_SCALE:
                local_norm = min(local_score / NORM_DIV, NORM_CAP)
            else:
                local_norm = min(local_score / 50.0, 3.0)
            if PREDICT_ENABLED and PREDICT_MODE == "arrival":
                effective = local_norm + PRED_GAIN * self.arrival_ema.get(direction, 0.0)
            else:
                predicted_norm = (self.congestion_score.get(direction, 0.0)
                                  if PREDICT_ENABLED else 0.0)
                effective = max(local_norm, predicted_norm)
            down = (self._get_downstream_load(direction)
                    if DOWNSTREAM_ENABLED else 0.0)
            pressures[direction] = effective - down
        coord = self._coordination_bonus()
        if coord:
            self.coord_assists += 1
        phase_pressure = {}
        for p, share in self.service().items():
            phase_pressure[p] = sum(
                w * (pressures[d] + coord.get(d, 0.0)) for d, w in share.items()
            )
        return pressures, phase_pressure

    def service(self):
        """
        [FIX PH-1] phase -> {approach direction: share of that approach's
        movements released (G or g) in that phase}, read once from the
        signal program. Falls back to the old fixed map if disabled.
        """
        if self._service is not None:
            return self._service
        if not PHASE_MAP_FROM_PROGRAM:
            self._service = {0: {"N": 1.0, "S": 1.0}, 2: {"E": 1.0, "W": 1.0}}
            return self._service
        links = traci.trafficlight.getControlledLinks(self.controlled_tls)
        phases = traci.trafficlight.getAllProgramLogics(
            self.controlled_tls)[0].phases
        total = defaultdict(int)
        for lk in links:
            if lk:
                d = self._get_lane_direction(lk[0][0])
                if d != "unknown":
                    total[d] += 1
        svc = {}
        for i, ph in enumerate(phases):
            st_ = ph.state
            if "y" in st_ or not any(c in "Gg" for c in st_):
                continue                    # yellow / all-red
            cnt = defaultdict(int)
            for k, c in enumerate(st_):
                if c in "Gg" and k < len(links) and links[k]:
                    d = self._get_lane_direction(links[k][0][0])
                    if d != "unknown":
                        cnt[d] += 1
            svc[i] = {d: cnt[d] / total[d] for d in cnt}
        self._service = svc
        return svc

    def phase_for_direction(self, direction):
        """[FIX PH-1] The green phase that releases most of `direction`."""
        svc = self.service()
        best = max(svc, key=lambda p: (svc[p].get(direction, 0.0),
                                       -sum(svc[p].values())))
        return best if svc[best].get(direction, 0.0) > 0 else None

    def _track_phase(self, now):
        """Record when the CURRENT green really started, whoever started it."""
        try:
            p = traci.trafficlight.getPhase(self.controlled_tls)
        except traci.exceptions.TraCIException:
            return None
        if p != self._seen_phase:
            if p in self.service():
                self.green_start = now
            self._seen_phase = p
        return p

    def control_tick(self):
        """
        [FIX SW-4] The switching law, run every EMERGENCY_SENSE_INTERVAL.

        On a green:
          * elapsed < min_green            -> hold
          * elapsed >= G_MAX               -> end it (through yellow)
          * other phase beats this one by
            SWITCH_MARGIN (phase totals)   -> end it (through yellow)
          * otherwise                      -> hold
        "Hold" re-pins the remaining duration to just past the next tick, so
        SUMO's static program can never advance the phase on its own. Yellow
        is never interrupted and always runs its programmed 3 s.
        """
        if not (OWN_SIGNAL and self.has_tls) or self.in_eca_mode:
            return
        now = traci.simulation.getTime()
        cur = self._track_phase(now)
        svc = self.service()
        if cur not in svc:
            return                      # yellow: let it clear
        elapsed = now - self.green_start
        _, phase_pressure = self._phase_pressures()
        others = [p for p in svc if p != cur]
        other = max(others, key=phase_pressure.get)
        margin = phase_pressure[other] - phase_pressure[cur]

        switch = False
        reason = None
        if elapsed >= G_MAX:
            # Max-out, unless no vehicle is waiting for the other phase
            # (standard actuated "max-out on call" -- switching with nobody to
            # serve only spends a yellow).
            other_dirs = [d for d in svc[other]
                          if svc[other][d] > svc[cur].get(d, 0.0)]
            if sum(self.weighted_queue.get(d, 0.0) for d in other_dirs) > 0:
                switch, reason = True, "max_green"
        elif elapsed >= self.min_green and margin >= SWITCH_MARGIN:
            switch, reason = True, "pressure"

        try:
            if switch:
                y = self._advance_through_yellow(cur)
                self.last_switch_time = now
                self.n_switch_own += 1
                self.log.append({
                    "time": now, "event": "phase_switched",
                    "from_phase": cur, "to_phase": other, "via_yellow": y,
                    "reason": reason, "held_s": round(elapsed, 1),
                    "pressure": round(phase_pressure[other], 3),
                    "pressure_cur": round(phase_pressure[cur], 3),
                })
            else:
                hold = float(EMERGENCY_SENSE_INTERVAL + 2)
                traci.trafficlight.setPhaseDuration(self.controlled_tls, hold)
                self.current_controlled_phase = cur
        except traci.exceptions.TraCIException as e:
            print(f"[IMA-{self.id}] control_tick error: {e}")

    def _get_downstream_load(self, direction):
        """
        Get normalized load at downstream neighbor
        in the given direction.
        Returns 0.5 (neutral) if no data available.

        BUG FIX: same class of bug as _get_upstream_score() — was
        keying into self.neighbor_scores with a symbolic string
        that never matched a real node ID, so this always fell
        through to the neutral 0.5 default. That meant DIANA's
        max-pressure-style decide() was computing
        `pressure = local_norm - 0.5` (a constant), never actually
        reading real downstream congestion — a likely major
        contributor to DIANA underperforming the Max-Pressure
        baseline, which does read real downstream data correctly.
        Direction "N" (traffic moving north) heads TO the node to
        the North, so its downstream neighbor is compass direction
        "N" itself — unlike upstream, downstream compass direction
        equals queue direction directly.
        """
        downstream_id = get_directional_neighbor(self.id, direction, self.all_node_ids)

        if downstream_id and downstream_id in self.neighbor_scores:
            scores = self.neighbor_scores[downstream_id].get(
                "scores", {}
            )
            raw = scores.get(direction, 0.0)
            if SHARED_SCALE:
                return min(raw / NORM_DIV, NORM_CAP)
            return min(raw / 50.0, 1.0)

        return 0.5  # neutral assumption if no data (edge of grid, or not yet received)

    # ── [FIX RR-1] Local one-hop turn advice ──────────────────────────
    # This replaces an empty stub. Rerouting had been abandoned in favour
    # of signal-only control (Table I: "None (Signal Only)"), leaving PHI
    # and REROUTE_CAP declared at module level and referenced nowhere,
    # while the paper's title promised rerouting. This is BLOCKER #1.
    #
    # The decision is deliberately local, so the paper's decentralization
    # and no-central-coordinator claims survive: an agent acts only on
    # vehicles on ITS OWN approach edges, diverts them only to one of ITS
    # OWN outgoing links, and uses only its own state plus the one-hop
    # neighbour broadcasts it already receives. No network-wide travel
    # times are consulted and no global route table is built.
    #
    # What the agent issues is a TURN instruction, not a route: "at this
    # junction, go that way instead". The vehicle's own navigation then
    # re-paths to its unchanged destination from there, which is also how
    # this works in practice -- a sign or a V2I message changes the next
    # turn, the driver's satnav handles the rest. That re-path is the
    # vehicle's, not the agent's, and the paper should say so plainly
    # rather than imply the agent computed a new route.
    def _execute_rerouting(self):
        """
        Divert a capped fraction of approaching vehicles away from an
        outgoing link the agent PREDICTS will saturate.

        Returns the number of vehicles advised this interval.
        """
        if not REROUTE_ENABLED or self.in_eca_mode:
            # Never fight the emergency corridor: ECA is holding a green
            # for an EV, and diverting traffic across its path during the
            # episode would work against the preemption.
            return 0
        if REROUTE_MODE == "traveltime":
            return self._advise_by_travel_time()

        if self._valid_edges is None:
            try:
                self._valid_edges = set(traci.edge.getIDList())
            except traci.exceptions.TraCIException:
                return 0

        # Outgoing links, with the agent's forecast of each one's load.
        # Edge ids in diana_network.net.xml follow "<from><to>", so the
        # link from here to neighbour n is simply self.id + n.
        outgoing = {}
        for d in ("N", "S", "E", "W"):
            nb = get_directional_neighbor(self.id, d, self.all_node_ids)
            if nb and f"{self.id}{nb}" in self._valid_edges:
                outgoing[d] = (nb, self.downstream_load_ema.get(d, 0.5))

        congested = {d: v for d, v in outgoing.items() if v[1] > PHI}
        if not congested:
            return 0

        # Candidate diversions, best (emptiest forecast) first. Require a
        # material improvement, not just any lower number, so vehicles are
        # not shuffled between two equally loaded links -- that churn is a
        # plausible reason reactive rerouting degrades this network.
        alternatives = sorted(
            ((load, d, nb) for d, (nb, load) in outgoing.items()
             if load <= PHI),
            key=lambda t: t[0]
        )
        if not alternatives:
            return 0

        advised = 0
        for d, (nb_j, load_j) in congested.items():
            congested_edge = f"{self.id}{nb_j}"

            # Vehicles currently approaching THIS junction whose next hop
            # is the link we want to protect.
            candidates = []
            for m in self.neighbors:
                incoming = f"{m}{self.id}"
                if incoming not in self._valid_edges:
                    continue
                try:
                    vids = traci.edge.getLastStepVehicleIDs(incoming)
                except traci.exceptions.TraCIException:
                    continue
                for v in vids:
                    try:
                        if traci.vehicle.getVehicleClass(v) == "emergency":
                            continue
                        route = traci.vehicle.getRoute(v)
                        idx   = traci.vehicle.getRouteIndex(v)
                        if idx + 1 < len(route) and route[idx + 1] == congested_edge:
                            candidates.append((v, route, idx, m))
                    except traci.exceptions.TraCIException:
                        continue

            if not candidates:
                continue

            # REROUTE_CAP bounds the share diverted per interval. Diverting
            # everything would simply move the jam to the alternative link
            # and invite oscillation between the two.
            cap = max(1, int(len(candidates) * REROUTE_CAP))

            for v, route, idx, came_from in candidates[:cap]:
                alt = next(
                    (nb for load, dd, nb in alternatives
                     if nb != came_from and load < load_j - 0.15),
                    None
                )
                if alt is None:
                    continue
                alt_edge = f"{self.id}{alt}"
                cur_edge = route[idx]
                dest     = route[-1]
                if alt_edge == cur_edge or alt_edge == dest:
                    continue
                try:
                    # One hop of the agent's choosing, then the vehicle
                    # re-paths itself to its original destination.
                    #
                    # [FIX RR-2] This used to be setRoute([cur, alt]) followed
                    # by changeTarget(v, dest). changeTarget() recomputes the
                    # route FROM THE CURRENT EDGE, which silently replaced the
                    # advised hop with the vehicle's fastest path -- usually
                    # the original one. The advice was undone the moment it
                    # was given (results were bit-identical with rerouting on
                    # or off). Now the vehicle's own re-path starts AFTER the
                    # advised link, so the turn actually happens.
                    if not REROUTE_FIX:
                        traci.vehicle.setRoute(v, [cur_edge, alt_edge])
                        traci.vehicle.changeTarget(v, dest)
                    else:
                        tail = traci.simulation.findRoute(alt_edge, dest).edges
                        if not tail or tail[0] != alt_edge:
                            continue
                        if len(tail) > 1 and tail[1] == f"{alt_edge[2:]}{alt_edge[:2]}":
                            continue        # would U-turn straight back
                        traci.vehicle.setRoute(v, [cur_edge] + list(tail))
                except traci.exceptions.TraCIException:
                    # Unreachable from the alternative, or the vehicle left
                    # the edge between the query and the command. Leave it
                    # on its original route.
                    continue
                advised += 1
                self.reroute_count += 1
                self.log.append({
                    "time":            traci.simulation.getTime(),
                    "event":           "reroute_advice",
                    "agent":           self.id,
                    "direction":       d,
                    "avoided_edge":    congested_edge,
                    "diverted_to":     alt_edge,
                    "predicted_load":  round(load_j, 3),
                    "alt_load":        round(
                        next((l for l, dd, nb in alternatives
                              if nb == alt), 0.0), 3)
                })

        return advised

    # ── [FIX RR-3] travel-time forecast and advice ─────────────────────
    _edge_ff = {}   # class-level cache: edge -> (length, free-flow speed)

    @classmethod
    def _ff(cls, edge):
        if edge not in cls._edge_ff:
            ln = traci.lane.getLength(f"{edge}_0")
            vmax = traci.lane.getMaxSpeed(f"{edge}_0")
            cls._edge_ff[edge] = (ln, max(vmax, 0.1))
        return cls._edge_ff[edge]

    def _tt_ratio_now(self, edge):
        """Current tt/tt_free on `edge`, as the downstream junction's camera
        reports it: mean speed of vehicles on the link (free flow if empty)."""
        try:
            n = traci.edge.getLastStepVehicleNumber(edge)
            if n == 0:
                return 1.0
            v = traci.edge.getLastStepMeanSpeed(edge)
        except traci.exceptions.TraCIException:
            return 1.0
        ln, vff = self._ff(edge)
        return max(1.0, vff / max(v, 0.5))

    def _update_tt_forecast(self):
        """EMA-with-trend forecast of r for each outgoing link."""
        if not hasattr(self, "tt_level"):
            self.tt_level, self.tt_trend = {}, {}
        for d in ("N", "S", "E", "W"):
            nb = get_directional_neighbor(self.id, d, self.all_node_ids)
            if not nb:
                continue
            e = f"{self.id}{nb}"
            if self._valid_edges is not None and e not in self._valid_edges:
                continue
            r = self._tt_ratio_now(e)
            if not PREDICT_ENABLED:
                self.tt_level[e], self.tt_trend[e] = r, 0.0
                continue
            lv = self.tt_level.get(e, r)
            tr = self.tt_trend.get(e, 0.0)
            new_lv = (1 - ALPHA) * r + ALPHA * (lv + tr)
            self.tt_trend[e] = (1 - ALPHA) * (new_lv - lv) + ALPHA * tr
            self.tt_level[e] = new_lv

    def _tt_forecast(self, e):
        lv = getattr(self, "tt_level", {}).get(e)
        if lv is None:
            return self._tt_ratio_now(e)
        return max(1.0, lv + getattr(self, "tt_trend", {}).get(e, 0.0))

    def _advise_by_travel_time(self):
        if self._valid_edges is None:
            try:
                self._valid_edges = set(traci.edge.getIDList())
            except traci.exceptions.TraCIException:
                return 0
        self._update_tt_forecast()
        outgoing = {}
        for d in ("N", "S", "E", "W"):
            nb = get_directional_neighbor(self.id, d, self.all_node_ids)
            if nb and f"{self.id}{nb}" in self._valid_edges:
                e = f"{self.id}{nb}"
                outgoing[e] = self._tt_forecast(e)
        if not hasattr(self, "tt_base"):
            self.tt_base = {}
        now = traci.simulation.getTime()
        slow = {}
        for e, r in outgoing.items():
            base = self.tt_base.get(e, self.tt_level.get(e, r))
            abnormal = (r >= REROUTE_TT_TRIGGER and r >= REROUTE_ANOMALY * base
                        and now >= REROUTE_WARMUP)
            if abnormal:
                slow[e] = r
            else:   # baseline learns only from normal operation
                lv = self.tt_level.get(e, r)
                self.tt_base[e] = (REROUTE_BASELINE_ALPHA * base
                                   + (1 - REROUTE_BASELINE_ALPHA) * lv)
        if not slow:
            return 0
        advised = 0
        for cong, r_c in slow.items():
            cands = []
            for m in self.neighbors:
                inc = f"{m}{self.id}"
                if inc not in self._valid_edges:
                    continue
                try:
                    vids = traci.edge.getLastStepVehicleIDs(inc)
                except traci.exceptions.TraCIException:
                    continue
                for v in vids:
                    try:
                        if traci.vehicle.getVehicleClass(v) == "emergency":
                            continue
                        route = traci.vehicle.getRoute(v)
                        idx = traci.vehicle.getRouteIndex(v)
                        if idx + 1 < len(route) and route[idx + 1] == cong:
                            cands.append((v, route, idx))
                    except traci.exceptions.TraCIException:
                        continue
            if not cands:
                continue
            cap = max(1, int(len(cands) * REROUTE_CAP))
            for v, route, idx in cands[:cap]:
                cur, dest = route[idx], route[-1]
                # estimated time via the original next link: forecast on the
                # first hop, free flow for the rest of the original route
                ln, vff = self._ff(cong)
                t_orig = r_c * ln / vff + sum(
                    self._ff(e)[0] / self._ff(e)[1] for e in route[idx + 2:])
                best = None
                for alt, r_a in outgoing.items():
                    if alt == cong or alt == f"{cur[2:]}{cur[:2]}":
                        continue            # not the slow link, no U-turn
                    if alt == dest:
                        tail = [alt]
                    else:
                        try:
                            tail = list(traci.simulation.findRoute(alt, dest).edges)
                        except traci.exceptions.TraCIException:
                            continue
                    if not tail or tail[0] != alt or cong in tail:
                        continue
                    if len(tail) > 1 and tail[1] == f"{alt[2:]}{alt[:2]}":
                        continue
                    la, va = self._ff(alt)
                    t_alt = r_a * la / va + sum(
                        self._ff(e)[0] / self._ff(e)[1] for e in tail[1:])
                    if t_alt < t_orig * (1 - REROUTE_MIN_GAIN) and (
                            best is None or t_alt < best[0]):
                        best = (t_alt, tail)
                if best is None:
                    continue
                try:
                    traci.vehicle.setRoute(v, [cur] + best[1])
                except traci.exceptions.TraCIException:
                    continue
                advised += 1
                self.reroute_count += 1
                self.log.append({
                    "time": traci.simulation.getTime(), "event": "reroute_advice",
                    "agent": self.id, "avoided_edge": cong,
                    "diverted_to": best[1][0], "predicted_tt_ratio": round(r_c, 2),
                    "t_orig": round(t_orig, 1), "t_alt": round(best[0], 1),
                })
        return advised

    def _switch_to_congested_phase(self, congested_direction):
        """
        Kept for compatibility — logic now in
        _apply_max_pressure_phase().
        """
        pass

    def _notify_downstream(self, direction):
        """Flag downstream IMA that additional traffic is incoming."""
        # In practice: send a message to the downstream IMA object
        # Handled by the DIANA network controller class below
        pass

    def _handle_eca_mode(self):
        """
        ECA behavior with a clean exit plus a hard expiry safeguard.

        Primary exit (clean): once THIS node's own cameras have
        actually detected the EV locally (confirming it reached
        the intersection) and then stop detecting it (confirming
        it has cleared), ECA mode ends immediately. This is what
        was missing — previously the ONLY exit was the 45s timeout,
        so every downstream node stayed pinned in ECA mode for the
        full 45 seconds regardless of how quickly the EV actually
        passed through, which is the source of the lock/log-spam
        regression.

        We deliberately read self.locally_sensed_emergency here
        (set independently by sense() every cycle) rather than
        having sense() itself clear in_eca_mode — that coupling is
        what caused the earlier bug where a downstream node's flag
        was cleared before the EV had even arrived, since
        propagation notifies it in advance of physical arrival.

        Fallback exit (safety net): if for any reason the clean
        exit never fires (e.g. the EV re-routes off its expected
        trajectory, or a detection gap), ECA mode still hard-expires
        after 45 seconds so no intersection can be locked up
        indefinitely.
        """
        sim_time = traci.simulation.getTime()

        # ── Clean exit: EV confirmed arrived, now confirmed gone ──
        if self.locally_sensed_emergency:
            self.ev_seen_locally = True

        if self.ev_seen_locally and not self.locally_sensed_emergency:
            self.in_eca_mode    = False
            self.emergency_flag = False
            self.eca_entered_at = None
            self.ev_seen_locally = False
            self.log.append({
                "time":          sim_time,
                "event":         "ECA_clean_exit",
                "ev_trajectory": self.ev_trajectory
            })
            return

        # ── Fallback: hard expiry (ECA_MAX_DURATION) ──
        if self.eca_entered_at is not None:
            if sim_time - self.eca_entered_at > ECA_MAX_DURATION:
                self.in_eca_mode    = False
                self.emergency_flag = False
                self.eca_entered_at = None
                self.ev_seen_locally = False
                self.log.append({
                    "time":          sim_time,
                    "event":         "ECA_timeout_exit",
                    "ev_trajectory": self.ev_trajectory
                })
                return

        if self.has_tls:
            try:
                ev_phase = (self.phase_for_direction(self.ev_trajectory)
                            if PHASE_MAP_FROM_PROGRAM
                            else self._get_phase_for_direction(self.ev_trajectory))
                if ev_phase is not None:
                    # [FIX ECA-2] Pin only for one poll interval, and never
                    # past the episode's own expiry. The old flat 60s
                    # outlived the 45s ECA window, so the green stayed
                    # locked long after the EV had gone.
                    remaining = ECA_MAX_DURATION - (
                        sim_time - self.eca_entered_at
                        if self.eca_entered_at is not None else 0.0
                    )
                    pin = max(1.0, min(float(ECA_PHASE_PIN), remaining))
                    cur = self._track_phase(sim_time)
                    if ECA_VIA_YELLOW and cur != ev_phase:
                        # [FIX ECA-4] Reach the EV's green through the
                        # yellow, never green->green: a direct setPhase()
                        # showed an instant red to vehicles already in the
                        # box, which then braked hard in the EV's path.
                        if cur in self.service():
                            self._advance_through_yellow(cur)
                            self.last_switch_time = sim_time
                        # on a yellow: let it clear; the ring then reaches
                        # the opposite green and the next 3 s poll acts.
                    else:
                        if not ECA_VIA_YELLOW:
                            traci.trafficlight.setPhase(self.controlled_tls, ev_phase)
                        traci.trafficlight.setPhaseDuration(self.controlled_tls, pin)
                        self.current_controlled_phase = ev_phase
                        self.last_switch_time = sim_time
            except traci.exceptions.TraCIException as e:
                print(f"[IMA-{self.id}] ECA TLS error: {e}")

        self.log.append({
            "time":          sim_time,
            "event":         "ECA_active",
            "has_tls":       self.has_tls,
            "ev_trajectory": self.ev_trajectory
        })

    # ── [FIX CO-1] Offset coordination: receive side ──────────────────
    def receive_handoff(self, from_id, arrival_direction, eta, size):
        """
        An upstream neighbour is discharging a platoon toward this agent.

        `arrival_direction` is the compass direction the platoon will be
        travelling when it gets here, so it indexes the same direction
        space as weighted_queue and pressures -- the receiving agent does
        not need to know anything about the sender's geometry beyond that.

        A fresher announcement for the same direction replaces an older
        one rather than queueing: the sender re-announces on every fast
        tick while it is discharging, so the newest estimate is always
        the best one.
        """
        self.handoff_in[arrival_direction] = {
            "eta": eta, "size": size, "from": from_id
        }

    def _coordination_bonus(self):
        """
        Per-direction bonus for platoons predicted to arrive about now.

        Returned as a direction -> bonus dict so decide() can fold it into
        the phase totals of FIX SW-3 before taking the argmax. Stale
        announcements (ETA well past) are dropped so a missed platoon
        cannot pin a phase indefinitely.
        """
        if not COORD_ENABLED:
            return {}
        now = traci.simulation.getTime()
        bonus = {}
        for d, h in list(self.handoff_in.items()):
            dt = h["eta"] - now
            if dt < -COORD_WINDOW:
                del self.handoff_in[d]      # platoon has been and gone
                continue
            if abs(dt) <= COORD_WINDOW:
                # Linear taper: strongest at predicted arrival.
                w = 1.0 - (abs(dt) / COORD_WINDOW)
                bonus[d] = COORD_GAIN * w * min(h["size"] / 10.0, 1.0)
        return bonus

    def _coordination_hold(self):
        """
        Fast-path green-wave hold, called every EMERGENCY_SENSE_INTERVAL.

        decide() runs on the DELTA_T=30 s cadence, but a 200 m link is
        crossed in roughly 20 s, so a platoon announced and arriving
        inside one decision interval would never be acted on. This runs at
        the 3 s tick instead and does one narrow thing: if the phase
        already showing is the one serving an arriving platoon, top its
        duration back up so it is not dropped mid-platoon.

        It deliberately cannot switch phases and cannot exceed G_MAX. The
        max-green cap is what stopped the starvation documented in
        FIX SW-2, and a coordination hold allowed to run past it would
        reintroduce exactly that failure -- a green wave is not worth
        starving the cross street for. Anticipatory SWITCHING is handled
        by the bonus in decide(), where it has to win on pressure.
        """
        if not COORD_ENABLED or self.in_eca_mode or not self.has_tls:
            return False
        bonus = self._coordination_bonus()
        if not bonus:
            return False
        try:
            cur_phase = traci.trafficlight.getPhase(self.controlled_tls)
            if cur_phase in (1, 3):
                return False            # mid-clearance, leave it alone
            sim_time = traci.simulation.getTime()
            held = sim_time - self.last_switch_time
            if held >= G_MAX:
                return False            # cap owns this decision
            serving = ("N", "S") if cur_phase == 0 else ("E", "W")
            if not any(d in bonus for d in serving):
                return False            # platoon is for the other phase
            remaining = traci.trafficlight.getPhaseDuration(self.controlled_tls)
            want = min(float(EMERGENCY_SENSE_INTERVAL + 2), G_MAX - held)
            if want > remaining:
                traci.trafficlight.setPhaseDuration(self.controlled_tls, want)
                self.coord_holds += 1
                return True
        except traci.exceptions.TraCIException:
            return False
        return False

    def _advance_through_yellow(self, cur_phase):
        """
        [FIX SW-1] Leave the current green via its yellow clearance phase.

        Calling setPhase() with a GREEN index jumps green->green and skips
        clearance, showing an instant red to vehicles already committed into
        the junction. SUMO then logs "performs emergency braking ... because
        of a red traffic light" and those vehicles stop inside the box,
        blocking the movement just given green.

        The programs in diana_network.net.xml are the standard 4-phase ring
        (0 = NS green, 1 = yellow, 2 = EW green, 3 = yellow), so advancing to
        (cur_phase + 1) selects the correct yellow and SUMO's own ring then
        rolls on to the opposite green. No duration is set: the yellow must
        run its programmed clearance time.

        Shared by the pressure-driven switch and the G_MAX guard so the two
        paths cannot drift apart.
        """
        try:
            logic_all = traci.trafficlight.getAllProgramLogics(
                self.controlled_tls
            )
            n_phases = len(logic_all[0].phases) if logic_all else 4
        except (traci.exceptions.TraCIException, IndexError):
            n_phases = 4
        yellow_phase = (cur_phase + 1) % n_phases
        traci.trafficlight.setPhase(self.controlled_tls, yellow_phase)
        return yellow_phase

    def _get_phase_for_direction(self, direction):
        """Map a direction to the corresponding TLS phase index."""
        phase_map = {"N": 0, "S": 0, "E": 2, "W": 2}
        return phase_map.get(direction)

    def enter_eca_mode(self, ev_trajectory):
        """Called by upstream IMA via directional emergency channel.

        [FIX ECA-1/3] Refuses activation on a node with no traffic light.
        ECA's only action is setPhase/setPhaseDuration on self.controlled_tls,
        which is None here, so an unsignalised node in ECA mode can do
        nothing with the state. Worse, it cannot LEAVE it: the clean exit
        needs the node to sense the EV locally and then stop sensing it, and
        a node the EV never physically reaches never sets ev_seen_locally.
        Every such episode therefore ran the full ECA_MAX_DURATION safety
        net. In the 2026-10-09 run that was 1482 of 1914 ECA_active samples
        (77%) and 79 of 101 timeout exits (78%), all on the four
        unsignalised corner junctions A0/A2/C0/C2.

        Gated here as well as at the propagation site so no future caller
        can re-introduce the same state.
        """
        if not self.has_tls:
            return
        if not self.in_eca_mode:
            # Only stamp entry time on the FIRST trigger —
            # repeated triggers while already active must not
            # reset the expiry countdown
            self.eca_entered_at = traci.simulation.getTime()
            self.ev_seen_locally = False   # fresh activation, fresh state
        self.in_eca_mode = True
        self.ev_trajectory = ev_trajectory
        self.emergency_flag = True

    def get_state_packet(self):
        """Build the state packet for broadcast."""
        return {
            "id": self.id,
            "scores": dict(self.weighted_queue),
            "released": self._released_shares(),   # [FIX PR-1]
            "emergency_flag": self.emergency_flag,
            "ev_trajectory": self.ev_trajectory
        }

    def _released_shares(self):
        """[FIX PR-1] Share of each approach the current green releases.
        An unsignalised junction releases every approach; a yellow releases
        none. Read from this agent's own signal, so it is local state."""
        if not self.has_tls:
            return {d: 1.0 for d in ("N", "S", "E", "W")}
        if self._seen_phase is None or self._service is None:
            return {}
        return dict(self._service.get(self._seen_phase, {}))

    def _update_arrival_forecast(self):
        """[FIX PR-1] EMA of normalised traffic the upstream neighbour is
        releasing toward this junction, per arrival direction."""
        upstream_compass = {"N": "S", "S": "N", "E": "W", "W": "E"}
        for d in ("N", "S", "E", "W"):
            up = get_directional_neighbor(self.id, upstream_compass[d],
                                          self.all_node_ids)
            inflow = 0.0
            data = self.neighbor_scores.get(up) if up else None
            if data:
                raw = (data["scores"].get(d, 0.0)
                       * (data.get("released") or {}).get(d, 0.0))
                inflow = min(raw / NORM_DIV, NORM_CAP)
            self.arrival_ema[d] = (ALPHA * self.arrival_ema.get(d, 0.0)
                                   + (1 - ALPHA) * inflow)

    def get_log(self):
        return pd.DataFrame(self.log)


# ─────────────────────────────────────
# DIANA NETWORK CONTROLLER
# Manages all IMAs and inter-agent communication
# ─────────────────────────────────────
class DIANANetwork:
    def __init__(self, intersection_ids, adjacency,
                tls_nodes=None):
        """
        intersection_ids : all node IDs (TLS + priority)
        adjacency        : neighbor map for all nodes
        tls_nodes        : set of IDs that have traffic lights
        """
        if tls_nodes is None:
            tls_nodes = TLS_NODES   # use module-level constant

        self.agents = {
            iid: IMA(iid, adjacency.get(iid, []), all_node_ids=list(intersection_ids))
            for iid in intersection_ids
        }
        self.adjacency = adjacency
        self.time      = 0
        
        self.eca_entered_at = None

        print(f"[DIANA] Network initialized:")
        print(f"  Total nodes : {len(self.agents)}")
        print(f"  TLS nodes   : {[i for i in intersection_ids if i in tls_nodes]}")
        print(f"  Priority    : {[i for i in intersection_ids if i not in tls_nodes]}")

    def step(self):
        """Run one full DIANA sense-communicate-predict-decide cycle."""
        self.time = traci.simulation.getTime()

        # Step 1: All IMAs sense simultaneously
        for agent in self.agents.values():
            agent.sense()

        # Step 2: Primary channel — 1-hop broadcast (state only)
        self._broadcast()

        # Step 2b: Emergency channel — DIRECTIONAL propagation only
        self._propagate_emergency()

        # Step 3: All IMAs predict
        for agent in self.agents.values():
            agent.predict()

        # Step 4: All IMAs decide
        for agent in self.agents.values():
            agent.decide()

        # Step 5: [FIX RR-1] All IMAs issue local turn advice.
        # Kept as a separate stage, after every agent has set its signal,
        # so that (a) the rerouting ablation is one flag and one stage
        # rather than a change inside decide(), and (b) advice is issued
        # against the phases that are actually now showing, not against
        # phases some agents have yet to set this interval.
        self.reroutes_this_step = 0
        if not REROUTE_INTERVAL_FAST:
            for agent in self.agents.values():
                self.reroutes_this_step += agent._execute_rerouting()

    def _broadcast(self):
        """Primary channel: each agent receives its 1-hop neighbours' state."""
        state_packets = {
            iid: agent.get_state_packet()
            for iid, agent in self.agents.items()
        }

        for iid, agent in self.agents.items():
            for neighbor_id in self.adjacency[iid]:
                if neighbor_id in self.agents:
                    packet = state_packets[neighbor_id]

                    cascaded = {}
                    for nn_id in self.adjacency[neighbor_id]:
                        if nn_id in state_packets and nn_id != iid:
                            cascaded[nn_id] = state_packets[nn_id]["scores"]

                    agent.receive_neighbor_state(
                        neighbor_id,
                        packet["scores"],
                        cascaded=cascaded,
                        released=packet.get("released"),
                    )
            # NOTE: emergency propagation is handled separately via
            # directional targeting (_propagate_emergency).

    def _propagate_handoff(self):
        """
        [FIX CO-1] Offset coordination: announce side.

        For each signalised agent currently discharging a movement, tell
        the ONE downstream neighbour in that direction when the platoon
        should reach it. Strictly one hop, strictly local: the arrival
        estimate uses the length and measured mean speed of the sender's
        own outgoing edge, both of which the sender can read directly.

        Called from the fast path, so the estimate is refreshed every
        EMERGENCY_SENSE_INTERVAL while discharge continues and the
        receiver always holds the freshest ETA.
        """
        if not COORD_ENABLED:
            return
        now = traci.simulation.getTime()
        all_ids = list(self.agents.keys())
        for iid, agent in self.agents.items():
            if not agent.has_tls or agent.in_eca_mode:
                continue
            try:
                cur_phase = traci.trafficlight.getPhase(agent.controlled_tls)
            except traci.exceptions.TraCIException:
                continue
            if cur_phase not in (0, 2):
                continue            # only announce while actually serving
            serving = ("N", "S") if cur_phase == 0 else ("E", "W")
            for d in serving:
                nb = get_directional_neighbor(iid, d, all_ids)
                if not nb or nb not in self.agents:
                    continue
                if not self.agents[nb].has_tls:
                    continue        # nothing there to coordinate with
                edge = f"{iid}{nb}"
                try:
                    length = traci.lane.getLength(f"{edge}_0")
                    speed  = traci.edge.getLastStepMeanSpeed(edge)
                except traci.exceptions.TraCIException:
                    continue
                if speed < 0.5:
                    # Standing queue: no meaningful platoon in motion, and
                    # a near-zero speed would produce an absurd ETA.
                    continue
                eta = now + length / max(speed, COORD_NOMINAL_SPEED * 0.25)
                try:
                    size = traci.edge.getLastStepVehicleNumber(edge)
                except traci.exceptions.TraCIException:
                    size = 0
                if size <= 0:
                    continue
                self.agents[nb].receive_handoff(iid, d, eta, size)

    def _propagate_emergency(self):
        """
        Directional-only emergency propagation. An IMA that
        detects an EV locally sends the alert to exactly ONE
        downstream neighbor: the one physically ahead of the EV
        on its trajectory. No other agent is affected.

        Factored out of step() so update_emergency_state() (the
        fast path, see below) can reuse the exact same logic
        instead of a second copy that could drift out of sync.

        [FIX ECA-1] The hop is skipped when the downstream neighbor has no
        traffic light. The one-hop design is unchanged -- still exactly one
        recipient, never a broadcast -- but the recipient must be a node ECA
        can actually act on. Previously the hop was unconditional, so the
        four unsignalised corner junctions (A0/A2/C0/C2 in the 3x3 grid)
        were armed with a state they could neither use nor exit, and each
        burned the full ECA_MAX_DURATION. See enter_eca_mode() for the
        measured cost. In this topology the corners are the only
        unsignalised nodes and sit at the ends of the arterials, so there is
        no signalised node further downstream to forward to instead.
        """
        if not ECA_ENABLED:
            return
        all_node_ids = list(self.agents.keys())
        for iid, agent in self.agents.items():
            if agent.locally_sensed_emergency and agent.locally_sensed_trajectory:
                # [FIX ECA-5a] preempt here, for the approach the EV is on
                if ECA_LOCAL and agent.has_tls:
                    agent.enter_eca_mode(agent.locally_sensed_trajectory)

                if not ECA_PROPAGATE:
                    continue
                next_hop, arrive_dir = None, None
                if ECA_ROUTE_AWARE and agent.locally_sensed_ev_id:
                    # [FIX ECA-5b] warn the junction the EV will reach next
                    try:
                        ev = agent.locally_sensed_ev_id
                        route = traci.vehicle.getRoute(ev)
                        idx = traci.vehicle.getRouteIndex(ev)
                        if 0 <= idx and idx + 1 < len(route):
                            nxt = route[idx + 1]
                            if len(nxt) == 4 and nxt[:2] == iid:
                                next_hop = nxt[2:]
                                arrive_dir = EDGE_DIRECTION_MAP.get(
                                    (nxt[:2], nxt[2:]))
                    except traci.exceptions.TraCIException:
                        next_hop = None
                else:
                    next_hop = get_directional_neighbor(
                        iid, agent.locally_sensed_trajectory, all_node_ids
                    )
                    arrive_dir = agent.locally_sensed_trajectory
                if next_hop and arrive_dir and next_hop in self.agents:
                    if not self.agents[next_hop].has_tls:
                        continue
                    self.agents[next_hop].enter_eca_mode(arrive_dir)

    def update_emergency_state(self):
        """
        Fast-path emergency detection, propagation, and ECA
        exit-check — call this every EMERGENCY_SENSE_INTERVAL
        seconds from the sim loop, independent of the DELTA_T=30s
        call to step().

        This is deliberately narrow: it refreshes local sensing
        and lets any currently-active ECA agent check its own
        exit condition, but it does NOT run predict() or normal
        (non-ECA) decide() logic for every agent — that stays on
        the documented DELTA_T=30s control cadence. Only agents
        actually in ECA mode get evaluated here, via decide()
        itself (which routes straight to _handle_eca_mode() when
        in_eca_mode is True and returns immediately), so this
        can't accidentally trigger a non-ECA phase switch faster
        than min_green allows.
        """
        # Refresh local sensing for all agents. sense() also
        # recomputes weighted_queue, which is harmless here — it's
        # already treated as an instantaneous per-tick snapshot,
        # not an accumulator, so predict()/decide() at the next
        # DELTA_T tick just sees a freshER snapshot, not a
        # different kind of value.
        for agent in self.agents.values():
            agent.sense()

        self._propagate_emergency()

        # Any agent currently in ECA mode gets its exit condition
        # checked NOW instead of waiting up to 30s for the next
        # full step(). decide() is the correct entry point (not
        # _handle_eca_mode() directly) since it's the one place
        # that already gates "in ECA mode -> handle and return".
        for agent in self.agents.values():
            if agent.in_eca_mode:
                agent.decide()

        # [FIX CO-1] Coordination runs on the fast tick, not the DELTA_T
        # cycle: a 200 m link is crossed in ~20 s, so a platoon announced
        # and arriving within one 30 s decision interval could never be
        # acted on from step(). Announce first, then let each agent decide
        # whether to hold its green for what is inbound.
        self._propagate_handoff()
        for agent in self.agents.values():
            agent._coordination_hold()

        # [FIX SW-4] The switching decision runs here, every fast tick, on
        # fresh local sensing and a fresh 1-hop exchange (the same broadcast
        # as step(), just more often), so downstream terms are current.
        if OWN_SIGNAL:
            self._broadcast()
            if PREDICT_ENABLED and PREDICT_MODE == "arrival":
                for agent in self.agents.values():
                    agent._update_arrival_forecast()
            for agent in self.agents.values():
                agent.control_tick()
        if REROUTE_INTERVAL_FAST:
            for agent in self.agents.values():
                agent._execute_rerouting()

    def get_all_logs(self):
        logs = []
        for iid, agent in self.agents.items():
            df = agent.get_log()
            if not df.empty:
                df["agent"] = iid
                logs.append(df)
        if logs:
            return pd.concat(logs, ignore_index=True)
        return pd.DataFrame()