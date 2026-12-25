"""Selects the fixed reference setting (log ratio, step size) on the validation pairs.
The score of a setting is the potential of the reward measured against the default setting."""
import argparse, itertools, json
import numpy as np
from rlnst.config import cfg
from rlnst.data import load_dataset, make_eval_pairs
from rlnst.controller import Fixed
from rlnst.engine import evaluate_controller
from rlnst import measures as M

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["cifar10", "plantvillage"], default="cifar10")
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--rho", type=float, nargs="+", default=[0, 0.5, 1, 1.25, 1.5, 2, 3])
    ap.add_argument("--lr", type=float, nargs="+", default=[0.005, 0.01, 0.0167, 0.025, 0.035, 0.05])
    ap.add_argument("--default", type=float, nargs=2, default=[1.0, 0.05], help="default setting used as the comparison of the score")
    a = ap.parse_args()
    _, valp, testp = load_dataset(a.dataset, a.data_root); pairs = make_eval_pairs(valp, testp)
    base = evaluate_controller(lambda: Fixed(*a.default), pairs, "val"); best = None
    for rho, lr in itertools.product(a.rho, a.lr):
        r = evaluate_controller(lambda: Fixed(rho, lr), pairs, "val"); score = float(M.phi_np(r, base).mean())
        print(f"rho {rho:5.2f} lr {lr:7.4f} score {score:+.4f}", flush=True)
        if best is None or score > best[0]: best = (score, rho, lr)
    print(json.dumps(dict(reference_rho=best[1], reference_lr=best[2], score=best[0])))
