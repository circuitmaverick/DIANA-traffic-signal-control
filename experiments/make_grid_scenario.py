"""
Build an n x n grid scenario with the same construction as the paper's 3x3
network and a demand matched to its 1x profile.

    python experiments/make_grid_scenario.py 5
    python experiments/make_grid_scenario.py 8

Network: netgenerate with exactly the options recorded in the header of
network/diana_network.net.xml (200 m blocks, 2 lanes, 13.89 m/s,
tls.guess). For n = 3 this reproduces that file byte for byte below the
header, so the larger grids differ from the paper network only in size.
As in the 3x3 grid, the four corners come out unsignalised and every
other junction gets a 42/3/42/3 static program.

Demand: matched to the 3x3 1x profile on three quantities.
  * Mean load per directed edge (veh/h crossing an edge), computed from
    shortest-path routes. On a larger grid trips are longer, so matching
    the number of trips would overload it; matching edge load keeps the
    work per intersection the same.
  * Vehicle mix: the share of transit (bus) traffic and of emergency
    vehicles among all trips, as in the 3x3 file.
  * Flow granularity: standard flows of roughly the same size as the 3x3
    ones (about 300 veh/h each), between random origin and destination
    edges at least n-1 blocks apart, so most trips cross the grid.
Emergency vehicles are individual trips with random origin and destination
and exponentially distributed departures. Everything is drawn from a fixed
seed, so the files are reproducible.
"""
import os, random, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import sumolib  # noqa: E402

HORIZON = 3600
REF_NET = os.path.join(ROOT, "network", "diana_network.net.xml")
REF_ROU = os.path.join(ROOT, "network", "diana_demand.rou.xml")

VTYPES = open(REF_ROU).read().split("<flow", 1)[0].split("<routes>", 1)[1]
VTYPES = VTYPES.split("<!--")[0].rstrip()


def edge_load(net, flows):
    """Mean veh/h per directed edge for [(from, to, vph), ...]."""
    tot = 0.0
    for f, t, vph in flows:
        path, _ = net.getShortestPath(net.getEdge(f), net.getEdge(t))
        tot += vph * len(path)
    return tot / len([e for e in net.getEdges() if e.getFunction() == ""])


def reference():
    import xml.etree.ElementTree as ET
    net = sumolib.net.readNet(REF_NET)
    r = ET.parse(REF_ROU).getroot()
    std = [(f.get("from"), f.get("to"), float(f.get("vehsPerHour")))
           for f in r.iter("flow") if f.get("type") == "standard"]
    bus = [(f.get("from"), f.get("to"), float(f.get("vehsPerHour")))
           for f in r.iter("flow") if f.get("type") == "transit"]
    evs = [t for t in r.iter("trip") if float(t.get("depart")) < HORIZON]
    n_std = sum(v for *_, v in std)
    n_bus = sum(v for *_, v in bus)
    return {
        "load": edge_load(net, std + bus),
        "bus_share": n_bus / (n_std + n_bus),
        "ev_per_trip": len(evs) / (n_std + n_bus),
        "flow_size": n_std / len(std),
    }


def build(n, seed=2026):
    netf = os.path.join(ROOT, "network", "grid", f"grid{n}.net.xml")
    rouf = os.path.join(ROOT, "network", "grid", f"grid{n}_1x.rou.xml")
    cfgf = os.path.join(ROOT, "config", f"grid{n}_1x.sumocfg")
    os.makedirs(os.path.dirname(netf), exist_ok=True)
    subprocess.run(["netgenerate", "--grid", "--grid.number", str(n),
                    "--grid.length", "200", "--default.lanenumber", "2",
                    "--default.speed", "13.89", "--tls.guess", "true",
                    "-o", netf], check=True, capture_output=True)

    ref = reference()
    net = sumolib.net.readNet(netf)
    edges = sorted(e.getID() for e in net.getEdges() if e.getFunction() == "")
    rng = random.Random(seed + n)

    def node_xy(nid):
        return ord(nid[0]) - 65, int(nid[1:])

    def far_pair(min_blocks):
        while True:
            f, t = rng.choice(edges), rng.choice(edges)
            fx, fy = node_xy(f[:2]); tx, ty = node_xy(t[2:])
            if f != t and abs(fx - tx) + abs(fy - ty) >= min_blocks \
                    and t != f[2:] + f[:2]:
                return f, t

    # standard flows: add flows of ~ref flow size until edge load matches
    std, size = [], ref["flow_size"]
    target_std_load = ref["load"] * (1 - ref["bus_share"])
    while edge_load(net, std) < target_std_load:
        f, t = far_pair(n - 1)
        std.append([f, t, round(size * rng.uniform(0.6, 1.4))])
    # trim the last flow so the load lands on target
    over = edge_load(net, std) - target_std_load
    path, _ = net.getShortestPath(net.getEdge(std[-1][0]), net.getEdge(std[-1][1]))
    n_e = len([e for e in net.getEdges() if e.getFunction() == ""])
    std[-1][2] = max(20, round(std[-1][2] - over * n_e / len(path)))

    n_std = sum(v for *_, v in std)
    n_bus_total = n_std * ref["bus_share"] / (1 - ref["bus_share"])
    n_lines = max(2, n - 1)
    bus = [list(far_pair(n - 1)) + [round(n_bus_total / n_lines)]
           for _ in range(n_lines)]
    n_ev = round((n_std + n_bus_total) * ref["ev_per_trip"] * 10)  # 10 h of trips
    ev_t, t = [], 0.0
    rate = n_ev / 36000.0
    while True:
        t += rng.expovariate(rate)
        if t >= 36000:
            break
        ev_t.append(t)

    L = ["<routes>", VTYPES, "",
         f"      <!-- {n}x{n} grid, 1x profile matched to the 3x3 1x demand: "
         f"mean edge load {ref['load']:.1f} veh/h, bus share "
         f"{ref['bus_share']:.3f}, EVs per trip {ref['ev_per_trip']:.4f}. "
         f"Generated by experiments/make_grid_scenario.py, seed {seed + n}. -->", ""]
    flows = [("std", f, to, v, "standard") for f, to, v in std] + \
            [("bus", f, to, v, "transit") for f, to, v in bus]
    for i, (k, f, to, v, ty) in enumerate(flows):
        L.append(f'      <flow id="flow_{k}_{i}" type="{ty}" from="{f}" to="{to}" '
                 f'begin="0" end="36000" vehsPerHour="{v}" '
                 f'departLane="best" departSpeed="max"/>')
    for i, d in enumerate(ev_t):
        f, to = far_pair(2)
        L.append(f'      <trip id="ev_{i}" type="emergency" from="{f}" to="{to}" '
                 f'depart="{d:.1f}"/>')
    L.append("</routes>\n")
    open(rouf, "w").write("\n".join(L))

    cfg = open(os.path.join(ROOT, "config", "diana_simulation.sumocfg")).read()
    cfg = cfg.replace("../network/diana_network.net.xml", f"../network/grid/grid{n}.net.xml")
    cfg = cfg.replace("../network/diana_demand.rou.xml", f"../network/grid/grid{n}_1x.rou.xml")
    open(cfgf, "w").write(cfg)

    load = edge_load(net, [(f, t, v) for _, f, t, v, _ in flows])
    n_tls = sum(1 for j in net.getNodes() if j.getType() == "traffic_light")
    print(f"grid {n}x{n}: {n_tls} signals, {len(std)} std flows "
          f"({n_std} veh/h), {len(bus)} bus lines ({round(n_bus_total)} veh/h), "
          f"{sum(1 for d in ev_t if d < HORIZON)} EVs in the first hour; "
          f"edge load {load:.1f} veh/h (3x3: {ref['load']:.1f})")


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        build(int(arg))
