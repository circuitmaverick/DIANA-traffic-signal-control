"""
Scalability results: the 3x3 paper network against the 5x5 and 8x8 grids.

    python experiments/scale_tables.py OUT_DIR

Reads experiments/out/final.jsonl and final_dgmarl.jsonl (3x3, seeds 11-30)
and experiments/out/scale.jsonl (larger grids, plus 3x3 timing runs).
Writes tab_scale.tex and scale_numbers.json.
"""
import json, os, sys, statistics as st
from collections import defaultdict
from scipy.stats import wilcoxon

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "experiments", "out")
SYS = ["fixed30", "ccrgs", "dgmarl", "diana"]
NAME = {"fixed30": "Fixed-Time", "ccrgs": "CCRGS", "dgmarl": "DGMARL", "diana": "DIANA"}


def load():
    runs = defaultdict(dict)        # (grid, key) -> seed -> record
    for f in ("final.jsonl", "final_dgmarl.jsonl", "diana_v2.jsonl"):
        for l in open(os.path.join(OUT, f)):
            r = json.loads(l)
            if r.get("profile") != "1x" or "error" in r or r.get("incident"):
                continue
            if r["tag"] in ("fixed30 1x", "ccrgs 1x", "dgmarl 1x", "diana 1x"):
                key = r["system"]
                if key == "diana" and f == "final.jsonl":
                    runs[(3, "diana-max")][r["seed"]] = r
                    continue
                runs[(3, key)][r["seed"]] = r
            elif r["tag"] == "diana 1x --set PREDICT_ENABLED=False":
                runs[(3, "diana-nopred")][r["seed"]] = r
    timing = defaultdict(list)
    # scale.jsonl: baselines, no-prediction runs, and DIANA with the earlier
    # upstream-queue forecast (PREDICT_MODE="max", the default when they ran).
    # scale_v2.jsonl: DIANA with the arrival forecast (the current default).
    for fname, cur in (("scale.jsonl", False), ("scale_v2.jsonl", True)):
        path = os.path.join(OUT, fname)
        if not os.path.exists(path):
            continue
        for l in open(path):
            r = json.loads(l)
            if "error" in r:
                continue
            g = r.get("grid", 3)
            key = r["system"]
            if "PREDICT_ENABLED=False" in r["tag"]:
                key = "diana-nopred"
            elif key == "diana" and not cur:
                key = "diana-max"
            if "ctrl_ms_per_agent_call" in r:
                timing[(g, key)].append(r)
            if g != 3:
                runs[(g, key)][r["seed"]] = r
    # Timing comes from timing.jsonl when present: two seeds per grid and
    # system run one at a time on an otherwise idle machine, so that the
    # wall-clock figures are comparable across grids.
    tpath = os.path.join(OUT, "timing.jsonl")
    if os.path.exists(tpath):
        timing = defaultdict(list)
        for l in open(tpath):
            r = json.loads(l)
            if "error" not in r and "ctrl_ms_per_call" in r:
                timing[(r.get("grid", 3), r["system"])].append(r)
    return runs, timing


def r_sig(rs):
    return rs[0].get("n_signals") or 5


def paired(a, b, k="delay"):
    s = sorted(set(a) & set(b))
    x = [a[i][k] for i in s]; y = [b[i][k] for i in s]
    try:
        p = wilcoxon(x, y).pvalue
    except ValueError:
        p = 1.0
    return st.mean(x), st.mean(y), p, len(s), sum(1 for u, v in zip(x, y) if u < v)


def fmt_p(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def main(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    runs, timing = load()
    grids = sorted({g for g, _ in runs})
    num = {}
    rows = []
    for g in grids:
        d = runs.get((g, "diana"), {})
        if not d:
            continue
        sig = {3: 5}.get(g, next(iter(d.values())).get("n_signals"))
        cells = []
        for s in SYS:
            r = runs.get((g, s), {})
            if not r:
                cells.append(("--", "--")); continue
            m = st.mean(v["delay"] for v in r.values())
            e = st.mean(v["ev_mean"] for v in r.values() if v["ev_mean"] is not None)
            cells.append((f"{m:.1f}", f"{e:.1f}"))
            num[f"g{g}_{s}_delay"] = round(m, 1)
            num[f"g{g}_{s}_ev"] = round(e, 1)
            num[f"g{g}_{s}_n"] = len(r)
            num[f"g{g}_{s}_outside"] = round(st.mean(v["waiting_outside"] for v in r.values()), 1)
            num[f"g{g}_{s}_teleports"] = sum(v["teleports"] for v in r.values())
            if s != "diana":
                md, mb, p, n, wins = paired(d, r)
                num[f"g{g}_vs_{s}_delay_pct"] = round(100 * (md - mb) / mb, 1)
                num[f"g{g}_vs_{s}_delay_p"] = p
                num[f"g{g}_vs_{s}_delay_wins"] = f"{wins}/{n}"
                me, mbe, pe, n, wins = paired(d, r, "ev_mean")
                num[f"g{g}_vs_{s}_ev_pct"] = round(100 * (me - mbe) / mbe, 1)
                num[f"g{g}_vs_{s}_ev_p"] = pe
                num[f"g{g}_vs_{s}_ev_wins"] = f"{wins}/{n}"
        for abl in ("diana-nopred", "diana-max"):
            o = runs.get((g, abl), {})
            if o:
                md, mo, p, n, _ = paired(d, o)
                num[f"g{g}_{abl}_delay"] = round(mo, 1)
                num[f"g{g}_{abl}_delay_pct"] = round(100 * (mo - md) / md, 1)
                num[f"g{g}_{abl}_delay_p"] = p
                me, moe, pe, n, _ = paired(d, o, "ev_mean")
                num[f"g{g}_{abl}_ev_pct"] = round(100 * (moe - me) / me, 1)
                num[f"g{g}_{abl}_ev_p"] = pe
        t = timing.get((g, "diana"), [])
        if t:
            num[f"g{g}_ms_per_agent"] = round(st.mean(r["ctrl_ms_per_call"] for r in t) / (g * g), 2)
            num[f"g{g}_ms_per_call"] = round(st.mean(r["ctrl_ms_per_call"] for r in t), 1)
            num[f"g{g}_msgs_per_agent_s"] = round(st.mean(r["msgs_per_agent_s"] for r in t), 2)
        tg = timing.get((g, "dgmarl"), [])
        if tg:
            num[f"g{g}_dgmarl_ms_per_agent"] = round(st.mean(r["ctrl_ms_per_call"] for r in tg) / r_sig(tg), 2)
        nseed = len(d)
        rows.append((g, sig, nseed, cells))

    L = [r"\begin{table}[t]", r"\centering",
         r"\caption{Scaling with network size at matched demand (1$\times$). "
         r"Mean delay per vehicle (s) and mean EV clearance time (s); "
         r"ms/agent: DIANA's wall-clock time per agent per $3$\,s control tick, "
         r"including the simulator calls that stand in for camera reads; "
         r"msg/agent/s: packets received per agent per second.}",
         r"\label{tab:scale}", r"\setlength{\tabcolsep}{3.2pt}",
         r"\begin{tabular}{@{}l" + "c" * len(SYS) + r"cc@{}}", r"\toprule",
         r"Grid (signals, seeds) & " + " & ".join(NAME[s] for s in SYS)
         + r" & ms/agent & msg/agent/s \\", r"\midrule"]
    for g, sig, nseed, cells in rows:
        ms = num.get(f"g{g}_ms_per_agent"); msg = num.get(f"g{g}_msgs_per_agent_s")
        L.append(f"${g}\\times{g}$ ({sig}, {nseed}) delay & "
                 + " & ".join(c[0] for c in cells)
                 + f" & {f'{ms:.2f}' if ms is not None else '--'} & {f'{msg:.2f}' if msg is not None else '--'} \\\\")
        L.append(r"\quad EV clearance & " + " & ".join(c[1] for c in cells) + r" & & \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    open(os.path.join(out_dir, "tab_scale.tex"), "w").write("\n".join(L))
    json.dump(num, open(os.path.join(out_dir, "scale_numbers.json"), "w"), indent=1)
    for k, v in num.items():
        print(k, v)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(OUT, "tables"))
