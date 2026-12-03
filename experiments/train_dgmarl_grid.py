"""Train the DGMARL baseline on an n x n grid scenario.

    python experiments/train_dgmarl_grid.py 5 60   # grid, episodes

Same trainer, hyperparameters and seed as the 3x3 policy
(experiments/train_dgmarl_v2.py); only the network differs. The policy is
written to results_grid<n>/dgmarl_policy.pt.
"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "controller")); os.chdir(ROOT)
import baseline_dgmarl as bd
import grid_topology as gt
n = int(sys.argv[1])
eps = int(sys.argv[2]) if len(sys.argv) > 2 else 60
gt.install(n, bd)
os.makedirs("results", exist_ok=True)
bd.train_dgmarl("sumo", f"config/grid{n}_1x.sumocfg", episodes=eps, seed=42,
                out_dir=f"results_grid{n}")
