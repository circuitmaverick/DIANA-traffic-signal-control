"""
Uniform evaluation harness for DIANA vs baselines.

Every system is run through the SAME loop and the SAME metric code, so the
only thing that differs between rows is the controller.

Usage:
    python experiments/run_eval.py --system diana --profile 1x --seed 42
    python experiments/run_eval.py --system fixed --profile tidal --seed 7
    python experiments/run_eval.py --system diana --profile tidal --seed 7 \
        --set DELTA_T=10 --set COORD_ENABLED=True

Prints one JSON line with the metrics.

Metrics
  wait      mean over 30 s samples of mean getWaitingTime() over active
            vehicles  (identical to the project's runners / Table II)
  peakwait  max of those 30 s samples
  speed     mean over samples of mean speed
  queue     mean over samples of mean halting vehicles per lane
  arrived   vehicles arrived by t=END (counted every step)
  backlog   vehicles waiting to be inserted at t=END
  ttime     mean trip duration of completed non-EV trips (s)
  ev_mean   mean EV clearance (arrival - first-seen, both polled every
            step) over EVs that completed; ev_n / ev_total alongside
  ev_mean30 same EV clearance but with first-seen sampled every 30 s,
            exactly as the project's runners did (for reproducing the
            banked numbers)
"""
import argparse, json, os, sys, tempfile, statistics as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "controller"))
os.chdir(ROOT)

import traci

PROFILES = {
    "1x":    "config/diana_simulation.sumocfg",
    "tidal": "config/sim_tidal.sumocfg",
    "ramp":  "config/sim_ramp.sumocfg",
}
ALL_NODES = ["A0", "A1", "A2", "B0", "B1", "B2", "C0", "C1", "C2"]
TLS_NODES = ["A1", "B0", "B1", "B2", "C1"]
ADJACENCY = {
    "A0": ["A1", "B0"], "A1": ["A0", "A2", "B1"], "A2": ["A1", "B2"],
    "B0": ["A0", "B1", "C0"], "B1": ["A1", "B0", "B2", "C1"],
    "B2": ["A2", "B1", "C2"], "C0": ["B0", "C1"], "C1": ["B1", "C0", "C2"],
    "C2": ["B2", "C1"],
}


def parse_val(v):
    if v in ("True", "False"):
        return v == "True"
    try:
        return int(v)
    except ValueError:
        try:
            return float(v)
        except ValueError:
            return v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", required=True,
                    choices=["diana", "fixed", "fixed30", "dgmarl", "ccrgs"])
    ap.add_argument("--profile", default="1x", choices=list(PROFILES))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--end", type=int, default=3600)
    ap.add_argument("--demand-scale", type=float, default=1.0)
    ap.add_argument("--set", action="append", default=[],
                    help="override a diana_controller module constant, NAME=VALUE")
    ap.add_argument("--tag", default="")
    ap.add_argument("--grid", type=int, default=3,
                    help="n for an n x n grid; 3 is the paper network. Larger grids "
                         "are built by experiments/make_grid_scenario.py and run "
                         "the 1x profile only.")
    ap.add_argument("--incident", default="",
                    help="EDGE:START:END -- incident on EDGE between START and END "
                         "seconds: traffic crawls past at 2 m/s (about a third of "
                         "the link's capacity). Every turn stays possible. Applied "
                         "identically for every system. (A lane closure was tried "
                         "first and rejected: on this network lane 0 is the only "
                         "lane for some turns, so closing it strands vehicles.)")
    a = ap.parse_args()

    global ALL_NODES, TLS_NODES, ADJACENCY
    cfg = PROFILES[a.profile]
    if a.grid != 3:
        import grid_topology as gt
        if a.profile != "1x":
            raise SystemExit("larger grids have the 1x profile only")
        cfg = f"config/grid{a.grid}_1x.sumocfg"
        ALL_NODES = gt.nodes(a.grid)
        TLS_NODES = sorted(gt.tls_nodes(a.grid))
        ADJACENCY = gt.adjacency(a.grid)

    def topo(mod):
        if a.grid != 3:
            gt.install(a.grid, mod)
        return mod

    import time
    wall0 = time.perf_counter()
    tm = {"ctrl_s": 0.0, "calls": 0, "msgs": 0, "per_call": []}

    def timed(fn):
        def w(*args, **kw):
            t0 = time.perf_counter()
            r = fn(*args, **kw)
            dt = time.perf_counter() - t0
            tm["ctrl_s"] += dt
            tm["calls"] += 1
            tm["per_call"].append(dt)
            return r
        return w

    tmp = tempfile.mkdtemp(prefix="diana_eval_")
    cmd = ["sumo", "-c", cfg, "--step-length", "1",
           "--no-step-log", "--no-warnings", "--seed", str(a.seed),
           "--scale", str(a.demand_scale),
           "--tripinfo-output", os.path.join(tmp, "trip.xml"),
           "--summary-output", os.path.join(tmp, "sum.xml"),
           "--queue-output", os.path.join(tmp, "q.xml"),
           "--tripinfo-output.write-unfinished",
           "--statistic-output", os.path.join(tmp, "stat.xml")]
    traci.start(cmd)

    ctrl = None
    fast = None
    slow = None
    slow_every = 30
    if a.system == "diana":
        import diana_controller as dc
        topo(dc)
        for kv in a.set:
            k, v = kv.split("=", 1)
            if not hasattr(dc, k):
                raise SystemExit(f"unknown constant {k}")
            setattr(dc, k, parse_val(v))
        net = dc.DIANANetwork(ALL_NODES, ADJACENCY, tls_nodes=set(TLS_NODES))
        fast_every = dc.EMERGENCY_SENSE_INTERVAL
        slow_every = int(dc.DELTA_T)
        # count every 1-hop packet an agent receives (state broadcast and
        # platoon handoff); emergency alerts are counted by enter_eca_mode
        for name in ("receive_neighbor_state", "receive_handoff"):
            orig = getattr(dc.IMA, name)
            def counted(self, *args, _o=orig, **kw):
                tm["msgs"] += 1
                return _o(self, *args, **kw)
            setattr(dc.IMA, name, counted)
        fast = timed(net.update_emergency_state)
        slow = timed(net.step)
        ctrl = net
    elif a.system == "dgmarl":
        import baseline_dgmarl as bd
        topo(bd)
        pol = os.environ.get("DGMARL_POLICY", "results_v2/dgmarl_policy.pt")
        for kv in a.set:
            k, v = kv.split("=", 1); setattr(bd, k, parse_val(v))
            if k == "FIXED_INFRA":
                bd.DECISION_INTERVAL = 3 if parse_val(v) else bd.DELTA_T
        ctrl = bd.make_eval_controller(pol)
        ctrl.interval = bd.DECISION_INTERVAL
        fast_every = ctrl.interval
        fast = timed(ctrl.step)
    elif a.system == "ccrgs":
        import baseline_ccrgs as bc
        ctrl = bc.make_eval_controller()
        fast_every = ctrl.interval
        fast = timed(ctrl.step)
    elif a.system == "fixed30":
        # Exactly what controller/baselines.py FixedTimeBaseline does: cut the
        # first NS green to 30 s at t=0, then leave SUMO's 42/3/42/3 program
        # alone. This is the "Fixed-Time" row in all earlier results.
        for tls in TLS_NODES:
            traci.trafficlight.setPhase(tls, 0)
            traci.trafficlight.setPhaseDuration(tls, 30)
        fast_every = 10 ** 9
    else:
        fast_every = 10 ** 9

    samples = []
    arrived = 0
    ev_first, ev_first30, ev_arr = {}, {}, {}
    step = 0
    inc = None
    inc_speed = 13.89
    if a.incident:
        e, t0, t1 = a.incident.split(":")
        inc = (e, float(t0), float(t1), False, False)
    while traci.simulation.getTime() < a.end:
        if inc:
            e, t0, t1, on, off = inc
            tnow = traci.simulation.getTime()
            if not on and tnow >= t0:
                inc_speed = traci.lane.getMaxSpeed(f"{e}_0")
                traci.edge.setMaxSpeed(e, 2.0)
                inc = (e, t0, t1, True, off)
            elif on and not off and tnow >= t1:
                traci.edge.setMaxSpeed(e, inc_speed)
                inc = (e, t0, t1, True, True)
        traci.simulationStep()
        step += 1
        now = traci.simulation.getTime()
        arrived += traci.simulation.getArrivedNumber()
        for v in traci.simulation.getDepartedIDList():
            if v.startswith("ev_"):
                ev_first[v] = now
        for v in traci.simulation.getArrivedIDList():
            if v in ev_first and v not in ev_arr:
                ev_arr[v] = now
        if fast and step % fast_every == 0:
            fast()
        if step % slow_every == 0 and slow:
            slow()
        if step % 30 == 0:
            vids = traci.vehicle.getIDList()
            for v in vids:
                if v.startswith("ev_") and v not in ev_first30:
                    ev_first30[v] = now
            w = [traci.vehicle.getWaitingTime(v) for v in vids]
            s = [traci.vehicle.getSpeed(v) for v in vids]
            lanes = [l for l in traci.lane.getIDList() if not l.startswith(":")]
            q = [traci.lane.getLastStepHaltingNumber(l) for l in lanes]
            samples.append((st.mean(w) if w else 0.0, st.mean(s) if s else 0.0,
                            st.mean(q) if q else 0.0, len(vids)))

    backlog = traci.simulation.getMinExpectedNumber() - len(traci.vehicle.getIDList())
    pending = len(traci.simulation.getPendingVehicles()) if hasattr(traci.simulation, "getPendingVehicles") else None
    extra = {}
    if a.system == "diana":
        sw = sum(1 for ag in ctrl.agents.values() for r in ag.log if r.get("event") == "phase_switched")
        fm = sum(1 for ag in ctrl.agents.values() for r in ag.log if r.get("event") == "phase_forced_max_green")
        rr = sum(ag.reroute_count for ag in ctrl.agents.values())
        extra = {"switches": sw, "forced_maxgreen": fm, "reroutes": rr}
    traci.close()
    n_sig = len(TLS_NODES)
    sim_s = a.end
    if tm["calls"]:
        pc = sorted(tm["per_call"])
        extra.update({
            "n_signals": n_sig,
            "ctrl_ms_per_call": round(1000 * tm["ctrl_s"] / tm["calls"], 3),
            "ctrl_ms_per_call_p99": round(1000 * pc[int(0.99 * (len(pc) - 1))], 3),
            "ctrl_ms_per_agent_call": round(1000 * tm["ctrl_s"] / tm["calls"] / n_sig, 4),
            "msgs_per_agent_s": round(tm["msgs"] / len(ALL_NODES) / sim_s, 4),
        })
    extra["wall_s"] = round(time.perf_counter() - wall0, 1)
    extra["grid"] = a.grid

    # tripinfo
    import xml.etree.ElementTree as ET
    durs = []
    for t in ET.parse(os.path.join(tmp, "trip.xml")).getroot().iter("tripinfo"):
        if not t.get("id").startswith("ev_"):
            durs.append(float(t.get("duration")))

    # Network-wide delay that cannot be gamed by refusing entry: every vehicle
    # that was due to depart, inserted or not. timeLoss covers finished AND
    # still-running vehicles (write-unfinished); departDelay covers late
    # insertion; departDelayWaiting covers vehicles still queued outside.
    sr = ET.parse(os.path.join(tmp, "stat.xml")).getroot()
    vs = sr.find("vehicleTripStatistics").attrib
    veh = sr.find("vehicles").attrib
    safety = sr.find("safety").attrib
    tele = sr.find("teleports").attrib
    n_ins, n_wait = int(vs["count"]), int(veh["waiting"])
    tot = n_ins * (float(vs["timeLoss"]) + float(vs["departDelay"])) + n_wait * float(vs["departDelayWaiting"])
    delay = tot / max(1, n_ins + n_wait)

    evc = [ev_arr[v] - ev_first[v] for v in ev_arr]
    evc30 = [ev_arr[v] - ev_first30[v] for v in ev_arr if v in ev_first30]
    out = {
        "system": a.system, "profile": a.profile, "seed": a.seed,
        "scale": a.demand_scale, "tag": a.tag, "set": a.set,
        "incident": a.incident,
        "wait": round(st.mean(x[0] for x in samples), 3),
        "peakwait": round(max(x[0] for x in samples), 2),
        "speed": round(st.mean(x[1] for x in samples), 3),
        "queue": round(st.mean(x[2] for x in samples), 3),
        "active_end": samples[-1][3],
        "arrived": arrived,
        "pending": pending,
        "ttime": round(st.mean(durs), 2) if durs else None,
        "delay": round(delay, 2),
        "timeloss": float(vs["timeLoss"]),
        "waiting_outside": n_wait,
        "ebrake": int(safety["emergencyBraking"]),
        "teleports": int(tele["total"]),
        "ev_total": len(ev_first30) if ev_first30 else len(ev_first),
        "ev_n": len(evc),
        "ev_mean": round(st.mean(evc), 2) if evc else None,
        "ev_mean30": round(st.mean(evc30), 2) if evc30 else None,
        **extra,
    }
    print("RESULT " + json.dumps(out))


if __name__ == "__main__":
    main()
