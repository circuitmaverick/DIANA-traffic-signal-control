"""
Run many evaluation configs in parallel and append results to a JSONL file.

    python experiments/batch.py OUT.jsonl "diana 1x --set X=1" "fixed30 tidal" ... \
        --seeds 42,7,99 --jobs 2
Each spec is "<system> <profile> [extra run_eval args]".
"""
import argparse, json, os, shlex, subprocess, sys
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEEDS10 = [42, 7, 99, 1, 2, 3, 4, 5, 6, 8]


def run(spec, seed):
    parts = shlex.split(spec)
    system, profile, extra = parts[0], parts[1], parts[2:]
    cmd = [sys.executable, os.path.join(ROOT, "experiments", "run_eval.py"),
           "--system", system, "--profile", profile, "--seed", str(seed),
           "--tag", spec] + extra
    p = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
    for line in p.stdout.splitlines():
        if line.startswith("RESULT "):
            return json.loads(line[7:])
    return {"error": (p.stderr or p.stdout)[-800:], "tag": spec, "seed": seed}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("specs", nargs="+")
    ap.add_argument("--seeds", default="all")
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--skip-existing", action="store_true")
    a = ap.parse_args()
    seeds = SEEDS10 if a.seeds == "all" else [int(s) for s in a.seeds.split(",")]
    jobs = [(s, sd) for s in a.specs for sd in seeds]
    if a.skip_existing and os.path.exists(a.out):
        done = set()
        for l in open(a.out):
            try:
                r = json.loads(l)
                if "error" not in r:
                    done.add((r["tag"], r["seed"]))
            except Exception:
                pass
        jobs = [(s, sd) for s, sd in jobs if (s, sd) not in done]
        print(f"{len(jobs)} runs to do", flush=True)
    with ThreadPoolExecutor(a.jobs) as ex, open(a.out, "a") as f:
        for r in ex.map(lambda j: run(*j), jobs):
            f.write(json.dumps(r) + "\n"); f.flush()
            if "error" in r:
                print("ERR", r["tag"], r["seed"], r["error"][-300:])
            else:
                print(f'{r["tag"]:<60} s{r["seed"]:<3} wait={r["wait"]:7.2f} arr={r["arrived"]:5d} '
                      f'out={r["waiting_outside"]:4} delay={r["delay"]:7.2f} ev={r["ev_mean"]} ({r["ev_n"]}/{r["ev_total"]})')


if __name__ == "__main__":
    main()
