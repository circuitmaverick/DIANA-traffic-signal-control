import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "controller")); os.chdir(ROOT)
import baseline_dgmarl as bd
eps = int(sys.argv[1]) if len(sys.argv) > 1 else 60
bd.train_dgmarl("sumo", "config/diana_simulation.sumocfg", episodes=eps, seed=42, out_dir="results_v2")
