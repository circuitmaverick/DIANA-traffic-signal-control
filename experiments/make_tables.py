"""
Generate the LaTeX results tables for the paper directly from the raw JSONL
run files, so no number in the paper is transcribed by hand.

    python experiments/make_tables.py OUTDIR

Writes OUTDIR/tab_results.tex, tab_paired.tex, tab_ablation.tex and
numbers.json (every figure quoted in the prose, keyed by name).
"""
import json, os, sys, statistics as st
from collections import defaultdict
from scipy.stats import wilcoxon

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "experiments", "out")

V1 = ("final.jsonl", "incident.jsonl")   # DIANA runs made with PREDICT_MODE="max"

def load(*files):
    by = defaultdict(dict)
    for f in files:
        if not os.path.exists(os.path.join(OUT, f)):
            continue
        for l in open(os.path.join(OUT, f)):
            r = json.loads(l)
            if "error" in r:
                continue
            inc = r.get("incident") or ""
            scen = r["profile"] if not inc else f'inc_{inc.split(":")[0]}'
            tag = r["tag"].replace(f" --incident {inc}", "") if inc else r["tag"]
            by[(scen, tag)][r["seed"]] = r
            # Full-DIANA runs in the v1 files used the original upstream-queue
            # forecast; keep them as that ablation once diana_v2.jsonl
            # (arrival-aware forecast, the default) overrides the plain tag.
            if f in V1 and tag in ("diana 1x", "diana tidal"):
                by[(scen, tag + " --set PREDICT_MODE=max")][r["seed"]] = r
    return by

BY = load("final.jsonl", "final_dgmarl.jsonl", "final_dgmarl_old.jsonl", "incident.jsonl",
          "diana_v2.jsonl")

SCEN = [("1x", "Normal (1$\\times$)", "1x"), ("tidal", "Tidal", "tidal"),
        ("inc_A1B1", "Incident A1$\\to$B1", "1x"), ("inc_B1B2", "Incident B1$\\to$B2", "1x")]
SYS = [("fixed30", "Fixed-Time"), ("ccrgs", "CCRGS"), ("dgmarl", "DGMARL"), ("diana", "DIANA")]
METRICS = [("delay", -1, 1), ("wait", -1, 2), ("arrived", +1, 0),
           ("waiting_outside", -1, 0), ("ev_mean", -1, 1)]
LEGACY = ("--set OWN_SIGNAL=False --set SHARED_SCALE=False --set ECA_VIA_YELLOW=False "
          "--set PHASE_MAP_FROM_PROGRAM=False --set DEDUP_LANES=False --set ECA_LOCAL=False "
          "--set REROUTE_FIX=False")
ABL = [("ECA_ENABLED=False", "Emergency preemption (ECA)"),
       ("REROUTE_ENABLED=False", "Turn advice (rerouting)"),
       ("PREDICT_ENABLED=False", "Arrival forecast (prediction)"),
       ("PREDICT_MODE=max", "Arrival forecast $\\to$ upstream-queue forecast"),
       ("DOWNSTREAM_ENABLED=False", "Downstream-load term"),
       ("LEGACY", "All corrections (original control law)")]

NUM = {}

def get(scen, tag):
    return BY.get((scen, tag), {})

def tagname(sysk, prof):
    return f"{sysk} {prof}"

def vals(d, k):
    return [x[k] for x in d.values() if x.get(k) is not None]

def paired(a, b, k):
    s = sorted(set(a) & set(b))
    pr = [(a[i][k], b[i][k]) for i in s if a[i].get(k) is not None and b[i].get(k) is not None]
    return pr

def pfmt(p):
    if p != p:
        return "--"
    if p < 0.001:
        return "$<$0.001"
    return f"{p:.3f}"

def wil(pr):
    x, y = zip(*pr)
    if all(abs(u - v) < 1e-12 for u, v in pr):
        return 1.0
    try:
        return wilcoxon(x, y).pvalue
    except ValueError:
        return 1.0

# ---------- Table: mean +- sd per scenario/system ----------
rows = []
for scen, sname, prof in SCEN:
    block = []
    best = {}
    for k, sign, _ in METRICS:
        means = {}
        for sk, _ in SYS:
            v = vals(get(scen, tagname(sk, prof)), k)
            if v:
                means[sk] = st.mean(v)
        best[k] = (min if sign < 0 else max)(means, key=means.get)
    for i, (sk, sl) in enumerate(SYS):
        d = get(scen, tagname(sk, prof))
        cells = []
        for k, sign, dp in METRICS:
            v = vals(d, k)
            m, sd = st.mean(v), (st.stdev(v) if len(v) > 1 else 0.0)
            NUM[f"{scen}.{sk}.{k}.mean"] = m
            NUM[f"{scen}.{sk}.{k}.sd"] = sd
            if k in ("arrived", "waiting_outside"):
                txt = f"{m:.0f}"
            else:
                txt = f"{m:.{dp}f} $\\pm$ {sd:.{dp}f}"
            if best[k] == sk:
                txt = "\\textbf{" + txt + "}"
            cells.append(txt)
        NUM[f"{scen}.{sk}.n"] = len(d)
        NUM[f"{scen}.{sk}.teleports.mean"] = st.mean(vals(d, "teleports"))
        lead = f"\\multirow{{4}}{{*}}{{{sname}}}" if i == 0 else ""
        block.append(f"{lead} & {sl} & " + " & ".join(cells) + " \\\\")
    rows.append("\n".join(block))
tab = r"""\begin{table*}[t]
\caption{Performance over 20 seeds per scenario (mean $\pm$ standard deviation).
Normal and tidal demand use seeds 11--30; the incident scenarios use seeds 31--50.
Best mean per scenario in bold. Delay counts every vehicle due to depart,
including those still waiting to enter the network (Eq.~\eqref{eq:delay}).}
\label{tab:comparison}
\centering
\resizebox{\textwidth}{!}{%
\begin{tabular}{|l|l|c|c|c|c|c|}
\hline
\textbf{Scenario} & \textbf{System} & \textbf{Delay/veh $\bar{D}$ (s)} & \textbf{Avg.\ waiting $\bar{W}$ (s)} &
\textbf{Arrived $N_{arr}$} & \textbf{Waiting outside $N_{out}$} & \textbf{EV clearance $\bar{T}_{clear}$ (s)} \\ \hline
""" + "\n\\hline\n".join(rows) + r"""
\hline
\end{tabular}}
\end{table*}
"""

# ---------- Table: paired DIANA vs baselines ----------
prow = []
for scen, sname, prof in SCEN:
    R = get(scen, tagname("diana", prof))
    first = True
    for sk, sl in SYS[:-1]:
        O = get(scen, tagname(sk, prof))
        cells = []
        for k, sign in (("delay", -1), ("wait", -1), ("arrived", +1), ("ev_mean", -1)):
            pr = paired(R, O, k)
            mr = st.mean(a for a, _ in pr); mo = st.mean(b for _, b in pr)
            imp = (mo - mr) / mo * 100 if sign < 0 else (mr - mo) / mo * 100
            wins = sum(1 for a, b in pr if (a < b if sign < 0 else a > b))
            p = wil(pr)
            NUM[f"{scen}.vs_{sk}.{k}.imp"] = imp
            NUM[f"{scen}.vs_{sk}.{k}.wins"] = wins
            NUM[f"{scen}.vs_{sk}.{k}.n"] = len(pr)
            NUM[f"{scen}.vs_{sk}.{k}.p"] = p
            cells.append(f"{imp:+.1f}\\% ({wins}/{len(pr)}, {pfmt(p)})")
        lead = f"\\multirow{{3}}{{*}}{{{sname}}}" if first else ""
        first = False
        prow.append(f"{lead} & {sl} & " + " & ".join(cells) + " \\\\")
    prow.append("\\hline")
tabp = r"""\begin{table*}[t]
\caption{Paired comparison of DIANA against each baseline on matched seeds.
Each cell: DIANA's improvement $\Delta$ (Eqs.~\eqref{eq:relimprove}--\eqref{eq:relimprovespeed};
positive means DIANA is better), followed by (seeds on which DIANA is better / seeds compared,
two-sided Wilcoxon signed-rank $p$).}
\label{tab:paired}
\centering
\resizebox{\textwidth}{!}{%
\begin{tabular}{|l|l|c|c|c|c|}
\hline
\textbf{Scenario} & \textbf{DIANA vs.} & \textbf{Delay/veh} & \textbf{Avg.\ waiting} & \textbf{Arrived} & \textbf{EV clearance} \\ \hline
""" + "\n".join(prow) + r"""
\end{tabular}}
\end{table*}
"""

# ---------- Table: ablations ----------
arow = []
for key, label in ABL:
    cells = []
    for scen, sname, prof in SCEN:
        R = get(scen, tagname("diana", prof))
        tg = f"diana {prof} {LEGACY}" if key == "LEGACY" else f"diana {prof} --set {key}"
        O = get(scen, tg)
        if len(O) < 5:
            cells.append("n/r")
            continue
        sub = []
        for k in ("delay", "ev_mean"):
            pr = paired(R, O, k)
            mr = st.mean(a for a, _ in pr); mo = st.mean(b for _, b in pr)
            ch = (mo - mr) / mr * 100      # change when the component is removed
            p = wil(pr)
            NUM[f"{scen}.abl.{key}.{k}.change"] = ch
            NUM[f"{scen}.abl.{key}.{k}.p"] = p
            NUM[f"{scen}.abl.{key}.{k}.n"] = len(pr)
            NUM[f"{scen}.abl.{key}.{k}.off_mean"] = mo
            sub.append(f"{ch:+.1f}\\% ({pfmt(p)})")
        cells.append(" / ".join(sub))
    arow.append(f"{label} & " + " & ".join(cells) + " \\\\ \\hline")
taba = r"""\begin{table*}[t]
\caption{Ablations: change in delay per vehicle / EV clearance when one component
of DIANA is removed, relative to full DIANA on the same seeds (positive means the
system is worse without the component), with the two-sided Wilcoxon $p$ in
parentheses. n/r: not run.}
\label{tab:ablation}
\centering
\resizebox{\textwidth}{!}{%
\begin{tabular}{|l|c|c|c|c|}
\hline
\textbf{Component removed} & \textbf{Normal (1$\times$)} & \textbf{Tidal} & \textbf{Incident A1$\to$B1} & \textbf{Incident B1$\to$B2} \\ \hline
""" + "\n".join(arow) + r"""
\end{tabular}}
\end{table*}
"""

od = sys.argv[1] if len(sys.argv) > 1 else os.path.join(OUT, "tables")
os.makedirs(od, exist_ok=True)
open(os.path.join(od, "tab_results.tex"), "w").write(tab)
open(os.path.join(od, "tab_paired.tex"), "w").write(tabp)
open(os.path.join(od, "tab_ablation.tex"), "w").write(taba)
json.dump(NUM, open(os.path.join(od, "numbers.json"), "w"), indent=1, sort_keys=True)
print("ok", len(NUM), "numbers")
