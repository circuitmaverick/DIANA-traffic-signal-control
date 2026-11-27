# DIANA — control-law fixes, 27 Oct 2026

Every negative congestion result in the earlier experiments came from defects in
how DIANA drove the signals, not from the method itself. Each fix below is
behind its own switch in `controller/diana_controller.py`, so every one can
be turned off for an ablation. With all of them off, the code reproduces the
old banked numbers exactly (seed 42, normal demand: waiting 6.332 s,
2,821 arrived, EV 84.55 s under the old 30 s EV clock).

## The defects

| Switch | What was wrong | Evidence |
|---|---|---|
| `PHASE_MAP_FROM_PROGRAM` | Code assumed phase 0 = N/S and phase 2 = E/W at all five signals. At **B0 and B2, phase 0 serves E/W** and phase 2 serves N/S; at the four T-junctions phase 2 also releases part of the opposing approach. DIANA served the wrong road at two of five signals whenever it acted on pressure. | Trace at B0 (seed 42): with E/W pressure 1.7 vs N/S −0.6, DIANA held phase 2 for 79 s while the eastbound A0→B0 queue grew from 8 to 21 halted vehicles. It drained only when phase 0 came round. |
| `OWN_SIGNAL` | DIANA decided only every 30 s and never held its greens. Its extension test compared against `getPhaseDuration()` (the phase's *total* length, not time remaining), so extensions almost never fired and SUMO's static 42/3/42/3 program kept running underneath. It also never noticed SUMO switching, so "time held" was stale and fresh greens were force-ended. | Seed 42, one hour: SUMO's program made 806 of 1,157 phase changes; DIANA made 351. 205 greens lasted only 10–15 s. |
| `DEDUP_LANES` | `getControlledLanes()` lists a lane once per movement it feeds; DIANA summed every entry, so multi-movement lanes were counted 2–3×. | `B1B0_1` and `A0B0_1` each appear three times at B0. |
| `SHARED_SCALE` | Local demand capped at 3.0 but downstream load at 1.0, so the downstream term could never offset a long local queue. | — |
| `ECA_LOCAL` | The junction an EV was actually approaching never preempted for it unless a neighbour had warned it first. | Seed 42: 22 of 23 ECA episodes ended by the 45 s timeout. |
| `ECA_VIA_YELLOW` | ECA jumped green→green, showing an instant red to vehicles in the box. | — |
| `REROUTE_FIX` | Turn advice was `setRoute([cur, alt])` then `changeTarget(dest)`. `changeTarget` re-plans from the current edge, overwriting the advised hop. Advice was undone the moment it was given. | Results were bit-identical with rerouting on or off. |

`ECA_ROUTE_AWARE` (warn the junction on the EV's actual next link) was tried
and left **off**: across six tuning seeds it held greens ~20 s early and cost
more general delay than it saved EV time.

## Baselines

- **DGMARL** had the same phase-map, double-counting and signal-ownership
  defects, plus max green was never enforced. Fixed identically
  (`FIXED_INFRA` in `controller/baseline_dgmarl.py`), decisions on the same
  3 s tick, and retrained from scratch: 60 episodes, seed 42, normal demand,
  same hyper-parameters as before.
- **CCRGS** never rerouted anyone at normal demand: its trigger is 55% edge
  occupancy and the busiest edge peaks at 54.7%. Its old Table II row was
  therefore SUMO's default signal program to the last decimal. Unchanged.
  Under tidal demand it does reroute.
- **Fixed-Time** (`controller/baselines.py`) shortens the first green to 30 s
  and then runs SUMO's 42/3/42/3 program. Reported both as "Fixed-Time"
  (as before) and "Default program" (untouched).

## Measurement changes

- **Delay per vehicle** added as the headline congestion metric: time lost by
  every vehicle due to depart, including those still queued *outside* the
  network at the end. The old "average waiting time" only counts vehicles
  already inside, so a controller that blocks entry looks better on it. Old
  DIANA blocked 200–270 vehicles per hour at the entrances.
- **EV clearance** now starts the clock at the actual departure step. The
  old runners only checked every 30 s, which shortened every system's
  clearance by about 15 s (same bias for all, so rankings were unaffected).

## How to reproduce

```
python experiments/batch.py OUT.jsonl "diana 1x" "fixed30 1x" ... --seeds 11,12,...,30
python experiments/analyze.py OUT.jsonl
```
`experiments/run_eval.py` runs every system through one loop with one
metric code path. Use `--set NAME=VALUE` for any DIANA switch.

## Results (20 fresh seeds, 11–30, none used in tuning)

All systems ran through `experiments/run_eval.py`. Raw rows are in
`experiments/out/final*.jsonl`, the full analysis in
`experiments/out/final_analysis.txt`. Mean ± sd over 20 seeds. Paired
tests are two-sided Wilcoxon signed-rank on matched seeds; "wins" counts
seeds where DIANA is better.

### Normal demand (1×, stationary)

| System | Delay/veh (s) | Avg waiting (s) | Arrived | EV clearance (s) |
|---|---|---|---|---|
| Fixed-Time | 70.08 ± 1.08 | 5.45 ± 0.07 | 3121 | 127.2 ± 5.3 |
| Default program (= CCRGS at 1×) | 71.43 ± 1.26 | 7.34 ± 0.11 | 3116 | 133.9 ± 8.4 |
| DGMARL (fixed setup, retrained) | **61.58 ± 12.41** | **3.14 ± 0.73** | 3124 | 101.0 ± 10.4 |
| DGMARL (old setup, old policy) | 78.53 ± 3.26 | 4.15 ± 0.24 | 3109 | 110.9 ± 11.2 |
| **DIANA** | 70.67 ± 4.42 | 4.60 ± 0.25 | 3126 | **68.4 ± 7.8** |
| DIANA, old control law | 217.99 ± 9.74 | 6.47 ± 0.22 | 2876 | 99.4 ± 16.8 |

- vs Fixed-Time: waiting −15.5% (20/20, p<0.0001); EV −46% (20/20, p<0.0001); delay and throughput level (p = 0.57 and 0.10).
- vs DGMARL (fixed): DGMARL better on delay (DIANA +14.8%, p = 0.03) and waiting; DIANA EV −32% (20/20, p<0.0001).
- vs old DIANA: delay −68%, nobody left outside (was 225), EV −31%; all 20/20.

### Tidal demand (volume held, direction ratio 8.2 : 1 → 0.24 : 1)

| System | Delay/veh (s) | Avg waiting (s) | Arrived | Stuck outside | EV clearance (s) |
|---|---|---|---|---|---|
| Fixed-Time | 358.8 ± 69.8 | 28.9 ± 15.3 | 3031 | 627 | 171.5 ± 34.5 |
| Default program | 338.5 ± 34.8 | 20.2 ± 6.7 | 3151 | 526 | 189.2 ± 37.8 |
| CCRGS | 287.9 ± 35.5 | 12.5 ± 3.6 | 3335 | 404 | 181.6 ± 22.9 |
| DGMARL (fixed, trained on 1× only) | 306.3 ± 75.9 | 19.4 ± 18.9 | 3147 | 545 | 177.2 ± 43.7 |
| **DIANA** | 293.2 ± 83.2 | **11.8 ± 9.3** | 3231 | 430 | **123.2 ± 52.5** |
| DIANA, old control law | 449.6 ± 65.8 | 28.5 ± 19.1 | 2753 | 890 | 230.7 ± 65.9 |

- vs Fixed-Time, all significant: delay −18.3% (17/20, p = 0.003), waiting −59% (p = 0.0005), arrived +6.6% (p = 0.03), stuck outside −31% (p = 0.004), EV −28% (18/20, p = 0.002).
- vs CCRGS: congestion level (all p > 0.16); EV −32% (19/20, p = 0.0015).
- vs DGMARL: waiting −39% (p = 0.007), stuck outside −21% (p = 0.02), EV −31% (19/20, p = 0.0006); delay and throughput level.
- Variance: on 2 of 20 seeds (16, 26) DIANA gridlocked (delay 551 and 460 s). Fixed-Time gridlocked on several others.

### Ablations (20 seeds each)

| Ablation | 1× effect | Tidal effect |
|---|---|---|
| ECA off | delay −8.0% (p = 0.001), EV +38% slower (20/20) | delay −9.7% (n.s., p = 0.28), EV +37% slower (p = 0.002), spread more than halves |
| Rerouting off | no measurable effect on anything | delay −7.8% (n.s., p = 0.26), spread more than halves |

(Percentages are the change from full DIANA when that component is switched off.)
| Old control law | delay ×3.1, 225 stuck outside | delay +53%, 890 stuck outside |

### Incident (20 more fresh seeds, 31–50)

The incident is applied identically for every system (`--incident EDGE:900:2100`).
At minute 15, traffic on one road slows to a crawl (2 m/s, about a third of
its capacity) for 20 minutes, with every turn still possible. It was run on
the two busiest roads under Fixed-Time, chosen in advance.

A lane closure was tried first and rejected. On this network lane 0 is the
only lane for some turns, so closing it strands vehicles until SUMO
teleports them, which is a network artifact rather than an incident.

**Incident on A1→B1**

| System | Delay/veh (s) | Avg waiting (s) | Arrived | Stuck outside | EV clearance (s) |
|---|---|---|---|---|---|
| Fixed-Time | 146.9 ± 37.2 | 11.36 | 3001 | 96 | 127.9 |
| Default program | 166.6 ± 38.3 | 14.79 | 2945 | 128 | 131.3 |
| CCRGS | 139.3 ± 20.6 | 12.09 | 3017 | 74 | 130.2 |
| DGMARL | 117.2 ± 27.9 | 5.93 | 3057 | 29 | 130.2 |
| **DIANA** | **92.1 ± 20.0** | **5.25** | **3115** | **0.3** | **72.1** |

**Incident on B1→B2**

| System | Delay/veh (s) | Avg waiting (s) | Arrived | Stuck outside | EV clearance (s) |
|---|---|---|---|---|---|
| Fixed-Time | 160.0 ± 31.3 | 9.29 | 2995 | 68 | 160.2 |
| Default program | 157.3 ± 29.8 | 11.22 | 3010 | 57 | 175.5 |
| CCRGS | 131.6 ± 13.6 | 9.24 | 3074 | 18 | 171.8 |
| DGMARL | 121.1 ± 15.3 | 4.88 | 3100 | 7 | 150.4 |
| **DIANA** | **87.5 ± 6.8** | **4.68** | **3112** | **0** | **84.2** |

DIANA's delay per vehicle against each baseline, paired, 20 seeds:

| vs | A1→B1 | B1→B2 |
|---|---|---|
| Fixed-Time | −37% (17/20, p = 0.0003) | −45% (20/20, p < 0.0001) |
| CCRGS | −34% (18/20, p = 0.0001) | −34% (20/20, p < 0.0001) |
| DGMARL | −21% (16/20, p = 0.004) | −28% (19/20, p < 0.0001) |

- EV clearance is 44–52% faster than every baseline at both locations (19–20/20 seeds).
- Throughput is significantly higher than every baseline except DGMARL at B1→B2 (level).
- Under an incident, DIANA beats the trained DGMARL on congestion as well. DGMARL was trained on normal demand without incidents.

### Rerouting and prediction: what the ablations say

| Component switched off | 1× | Tidal | Incident A1→B1 | Incident B1→B2 |
|---|---|---|---|---|
| Rerouting | no effect | n.s. (delay −7.8%) | n.s. | n.s. |
| EMA prediction | no effect | n.s. | n.s. | n.s. |

No difference reaches significance anywhere (all p > 0.07, 20 paired
seeds each). **Neither the turn advice nor the EMA predictor measurably
contributes to DIANA's results.** The gains come from decentralized
pressure-based signal control with the corrected phase map, and the EV
gains from local preemption.

A travel-time-based rerouting trigger was also designed and tested
(`REROUTE_MODE = "traveltime"`, tuning seeds 1–3 only) and rejected.
Queues held at red lights make every signalised link look congested,
so it fired 100–300 times an hour with no incident and made delay worse.
It is kept in the code as a documented negative result.

### What this means for the claims

1. **Emergency clearance:** the strongest result. DIANA is fastest in every comparison, in all four scenarios, by 28–52%, on 18–20 of 20 seeds.
2. **Congestion:** training-free DIANA significantly beats every baseline under incidents (including the trained DGMARL, by 21–28%), beats static timing and matches CCRGS and DGMARL under tidal demand, and matches static timing at normal demand. Only at the exact demand DGMARL was trained on is DGMARL better.
3. **Rerouting:** now actually diverts vehicles, but shows **no measurable benefit** in any scenario, including incidents. A travel-time redesign made things worse.
4. **Prediction (EMA):** **no measurable benefit** in any scenario.
5. **Cost of ECA:** about 9% extra delay for general traffic at normal demand. That is the price of the EV result and should be stated.

Points 3 and 4 matter for the title, which names "prediction" and
"rerouting". As measured, the contribution is decentralized, training-free
signal control with emergency preemption. Prediction and rerouting are
present and working as implemented, but they do not change the outcome.

### Retired numbers

Do not use any earlier DIANA, DGMARL or CCRGS figure in the paper. Every
one was produced with the defects above (DIANA 6.29/6.33 s waiting, EV
84.55/88.14 s, DGMARL 4.20 s, CCRGS 7.38 s, "+22.1% / +10.3% EV").
The old 10-seed EV result was directionally right but was measured on a
controller that served the wrong approaches at two junctions.

DGMARL retraining log: `results_v2/dgmarl_train.log`; reward curve
`results_v2/dgmarl_training_curve.csv` (10-episode mean −0.106 → −0.080,
flat from about episode 20). The wall-clock figure in its meta file is not
reliable (the CPU was shared with the evaluation runs).
