"""Trace actual signal phases under DIANA: who changed each phase, and how long greens really last."""
import os, sys, collections, statistics as st
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "controller")); os.chdir(ROOT)
import traci
import diana_controller as dc

profile = sys.argv[1] if len(sys.argv) > 1 else "config/diana_simulation.sumocfg"
seed = sys.argv[2] if len(sys.argv) > 2 else "42"
for kv in sys.argv[3:]:
    k, v = kv.split("="); setattr(dc, k, eval(v))
traci.start(["sumo", "-c", profile, "--seed", seed, "--no-step-log", "--no-warnings",
             "--tripinfo-output", "/tmp/t.xml", "--summary-output", "/tmp/s.xml", "--queue-output", "/tmp/q.xml"])
TLS = ["A1", "B0", "B1", "B2", "C1"]
ADJ = {"A0": ["A1", "B0"], "A1": ["A0", "A2", "B1"], "A2": ["A1", "B2"], "B0": ["A0", "B1", "C0"],
       "B1": ["A1", "B0", "B2", "C1"], "B2": ["A2", "B1", "C2"], "C0": ["B0", "C1"], "C1": ["B1", "C0", "C2"], "C2": ["B2", "C1"]}
net = dc.DIANANetwork(list(ADJ), ADJ, tls_nodes=set(TLS))
prev = {t: traci.trafficlight.getPhase(t) for t in TLS}
start = {t: 0 for t in TLS}
greens = collections.defaultdict(list)
auto_adv = collections.Counter(); ctrl_adv = collections.Counter()
for step in range(1, 3601):
    # phase just before controller acts this step
    before = {t: traci.trafficlight.getPhase(t) for t in TLS}
    if step % dc.EMERGENCY_SENSE_INTERVAL == 0:
        net.update_emergency_state()
    if step % dc.DELTA_T == 0:
        net.step()
    after = {t: traci.trafficlight.getPhase(t) for t in TLS}
    for t in TLS:
        if after[t] != before[t]:
            ctrl_adv[t] += 1
    traci.simulationStep()
    now = traci.simulation.getTime()
    for t in TLS:
        p = traci.trafficlight.getPhase(t)
        if p != after[t]:
            auto_adv[t] += 1           # SUMO's own program advanced it
        if p != prev[t]:
            if prev[t] in (0, 2):
                greens[(t, prev[t])].append(now - start[t])
            start[t] = now
            prev[t] = p
traci.close()
allg = [g for v in greens.values() for g in v]
print("green durations: n=%d mean=%.1f median=%.1f min=%.0f max=%.0f" % (len(allg), st.mean(allg), st.median(allg), min(allg), max(allg)))
hist = collections.Counter(min(int(g // 5) * 5, 60) for g in allg)
print("hist(5s bins):", dict(sorted(hist.items())))
print("phase changes by SUMO program:", dict(auto_adv), "total", sum(auto_adv.values()))
print("phase changes by DIANA:", dict(ctrl_adv), "total", sum(ctrl_adv.values()))
for t in TLS:
    ns = greens[(t, 0)]; ew = greens[(t, 2)]
    print(t, "NS green total %.0f s (%d)  EW green total %.0f s (%d)" % (sum(ns), len(ns), sum(ew), len(ew)))
