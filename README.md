# DIANA — Decentralized Intersection Agents for Network-wide Adaptation

Code, simulation scenarios and raw results for the paper

> A. Maity, "Agentic AI for Real-Time Traffic Congestion Prediction and Rerouting."

DIANA is a decentralized traffic-signal controller. Each signalized intersection
runs a lightweight agent (an *IMA*) that senses weighted approach queues,
forecasts inflow from its upstream neighbour's one-hop broadcast, and chooses
the phase by a max-pressure rule with hysteresis. Emergency vehicles trigger a
corridor pre-emption mode (ECA) that is propagated hop by hop. No central
server and no GPU are needed at run time.

Demand forecast: each agent adds to its local queue an exponential moving
average of the traffic its upstream neighbour is *releasing* toward it (the
neighbour's queue times the share its current green serves), updated every
3 s (`PREDICT_MODE="arrival"`, `PRED_GAIN=1.0`). The earlier forecast, which
treated the neighbour's whole queue as arriving demand, is kept as
`PREDICT_MODE="max"` for the ablation.

## Repository layout

| Path | Contents |
|---|---|
| `network/` | SUMO 3×3 grid network (`diana_network.net.xml`) and demand files: stationary (`diana_demand.rou.xml`), tidal (`demand_tidal.rou.xml`), ramp (`demand_ramp.rou.xml`) |
| `config/` | SUMO configurations, one per demand profile |
| `controller/diana_controller.py` | The DIANA controller. Every fix and component sits behind a module constant (e.g. `PREDICT_ENABLED`, `DOWNSTREAM_ENABLED`, `ECA_ENABLED`, `REROUTE_ENABLED`) so it can be ablated |
| `controller/baselines.py`, `baseline_ccrgs.py`, `baseline_dgmarl.py`, `baseline_max_pressure.py` | Baselines: Fixed-Time, CCRGS, DGMARL (graph-attention MARL) and max-pressure |
| `results_v2/dgmarl_policy.pt` | The trained DGMARL policy used in the paper (CPU, ~80 KB) |
| `experiments/run_eval.py` | One evaluation run: same loop and same metric code for every system; prints one `RESULT {json}` line |
| `experiments/batch.py` | Runs many configs × seeds in parallel and appends to a JSONL file |
| `experiments/analyze.py` | Paired Wilcoxon signed-rank comparison across seeds |
| `experiments/make_tables.py` | Regenerates the paper's results tables and every quoted number from the raw JSONL |
| `experiments/out/*.jsonl` | Raw per-seed results reported in the paper: `final*.jsonl` and `incident.jsonl` (3x3, baselines and the earlier forecast), `diana_v2.jsonl` (3x3, current DIANA and its ablations), `scale.jsonl` / `scale_v2.jsonl` (5x5 and 8x8) |
| `experiments/make_grid_scenario.py`, `network/grid/`, `config/grid*_1x.sumocfg` | Larger grids built like the 3x3 one, with demand matched to its 1x profile |
| `controller/grid_topology.py` | Topology tables for any n x n grid |
| `results_grid5/`, `results_grid8/` | DGMARL policies trained on the larger grids |
| `CHANGELOG_controller_fixes.md` | The control-law defects found and fixed, with the switch for each |

## Setup

Python 3.10+ and SUMO ≥ 1.20. The simplest route installs SUMO from PyPI:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt    # includes eclipse-sumo, which puts `sumo` on PATH
```

`torch` is needed only for the DGMARL baseline; the CPU build is enough.

## Running

A single run (one system, one demand profile, one seed):

```bash
python experiments/run_eval.py --system diana --profile 1x --seed 11
python experiments/run_eval.py --system dgmarl --profile tidal --seed 11
python experiments/run_eval.py --system diana --profile 1x --seed 11 --incident A1B1:900:2100
python experiments/run_eval.py --system diana --profile 1x --seed 11 --set PREDICT_ENABLED=False
```

- `--system`: `diana`, `fixed`, `fixed30`, `ccrgs`, `dgmarl`
- `--profile`: `1x` (stationary), `tidal`, `ramp`
- `--incident EDGE:START:END`: traffic on `EDGE` crawls at 2 m/s between `START` and `END` seconds
- `--set NAME=VALUE`: override any constant in `diana_controller.py` (ablations)

The full 20-seed evaluation, e.g. for the stationary and tidal profiles:

```bash
python experiments/batch.py experiments/out/my_run.jsonl \
    "diana 1x" "fixed30 1x" "ccrgs 1x" "dgmarl 1x" \
    "diana tidal" "fixed30 tidal" "ccrgs tidal" "dgmarl tidal" \
    --seeds 11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30 --jobs 4
```

## Larger grids

```bash
python experiments/make_grid_scenario.py 5 8          # already built; rebuilds identically
python experiments/run_eval.py --system diana --grid 8 --seed 11
python experiments/train_dgmarl_grid.py 8 60          # DGMARL for the 8x8 grid
DGMARL_POLICY=results_grid8/dgmarl_policy.pt python experiments/run_eval.py --system dgmarl --grid 8 --seed 11
python experiments/scale_tables.py experiments/out/tables
```

`run_eval.py` also records per-agent control time per tick and packets
received per agent per second.

## Reproducing the paper's tables

The tables and all numbers quoted in the text are generated from the raw results
in `experiments/out/`, not transcribed by hand:

```bash
python experiments/make_tables.py experiments/out/tables
python experiments/analyze.py experiments/out/final.jsonl experiments/out/final_dgmarl.jsonl
```

This writes `tab_results.tex`, `tab_paired.tex`, `tab_ablation.tex` and
`numbers.json`. Runs are deterministic for a given seed: re-running
`run_eval.py --system diana --profile 1x --seed 11` reproduces the matching line
of `experiments/out/final.jsonl` exactly.

To retrain the DGMARL policy instead of using the supplied one:
`python experiments/train_dgmarl_v2.py 60` (60 episodes, CPU).
