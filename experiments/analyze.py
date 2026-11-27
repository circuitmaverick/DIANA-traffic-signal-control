"""
Summarise a results JSONL: per (profile, tag) mean/sd, and paired comparisons
of every config against a reference config on the same seeds (Wilcoxon
signed-rank, two-sided; wins = seeds where the config is better).

    python experiments/analyze.py experiments/out/final.jsonl [--ref "diana"]
"""
import json, sys, argparse, statistics as st
from collections import defaultdict
from scipy.stats import wilcoxon

METRICS = [("delay", "Delay/veh (s)", -1), ("wait", "Avg waiting (s)", -1),
           ("arrived", "Arrived", +1), ("waiting_outside", "Stuck outside", -1),
           ("ev_mean", "EV clearance (s)", -1), ("peakwait", "Peak waiting (s)", -1)]


def load(path):
    rows = [json.loads(l) for l in open(path) if l.strip()]
    rows = [r for r in rows if "error" not in r]
    seen = {}
    for r in rows:                      # last result per (tag, profile, seed) wins
        seen[(r["tag"], r["profile"], r["seed"])] = r
    return list(seen.values())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--ref", default="diana {p}")
    ap.add_argument("--group-by-incident", action="store_true",
                    help="treat each incident location as its own profile")
    a = ap.parse_args()
    rows = [r for f in a.files for r in load(f)]
    by = defaultdict(dict)
    for r in rows:
        prof = r["profile"]
        if a.group_by_incident:
            inc = r.get("incident") or ""
            prof = f'{prof} incident {inc}' if inc else prof
            if inc:
                r = dict(r, tag=r["tag"].replace(f" --incident {inc}", ""))
        by[(prof, r["tag"])][r["seed"]] = r
    for prof in sorted({p for p, _ in by}):
        print(f"\n=== profile {prof} ===")
        tags = [t for p, t in by if p == prof]
        ref = a.ref.format(p=prof.split(" incident")[0])
        print(f"{'config':<44}{'n':>3}  " + "  ".join(f"{m[1]:>17}" for m in METRICS))
        for t in tags:
            d = by[(prof, t)]
            cells = []
            for k, _, _ in METRICS:
                v = [x[k] for x in d.values() if x.get(k) is not None]
                cells.append(f"{st.mean(v):8.2f}±{st.stdev(v) if len(v) > 1 else 0:<7.2f}" if v else f"{'-':>17}")
            print(f"{t[:44]:<44}{len(d):>3}  " + "  ".join(cells))
        if (prof, ref) not in by:
            continue
        R = by[(prof, ref)]
        print(f"\n  paired vs '{ref}' (Δ% = ref vs other; + means ref better; wins = seeds ref better)")
        for t in tags:
            if t == ref:
                continue
            O = by[(prof, t)]
            common = sorted(set(R) & set(O))
            out = []
            for k, name, sign in METRICS[:5]:
                pairs = [(R[s][k], O[s][k]) for s in common
                         if R[s].get(k) is not None and O[s].get(k) is not None]
                if len(pairs) < 5:
                    continue
                rv, ov = zip(*pairs)
                mr, mo = st.mean(rv), st.mean(ov)
                imp = 0.0 if mo == 0 else ((mo - mr) / mo * 100 if sign < 0 else (mr - mo) / mo * 100)
                wins = sum(1 for x, y in pairs if (x < y if sign < 0 else x > y))
                try:
                    p = wilcoxon(rv, ov).pvalue
                except ValueError:
                    p = 1.0
                out.append(f"{name.split(' (')[0]}: {imp:+.1f}% w{wins}/{len(pairs)} p={p:.4f}")
            print(f"  vs {t[:40]:<40} " + " | ".join(out))


if __name__ == "__main__":
    main()
