"""Evaluates a trained controller on the test pairs.   python evaluate.py --dataset cifar10 --controller runs/cifar10_seed0/controller.pt"""
import argparse, os
import numpy as np
from PIL import Image
from rlnst.config import cfg
from rlnst.data import load_dataset, make_eval_pairs
from rlnst.controller import RLController, Fixed, load_policy
from rlnst.engine import evaluate_controller
from rlnst import measures as M

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["cifar10", "plantvillage"], default="cifar10")
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--controller", required=True)
    ap.add_argument("--split", choices=["val", "test"], default="test")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    _, valp, testp = load_dataset(a.dataset, a.data_root)
    pairs = make_eval_pairs(valp, testp)
    pol = load_policy(a.controller)
    res = evaluate_controller(lambda: RLController(pol, False), pairs, a.split)
    ref = evaluate_controller(lambda: Fixed(cfg.rho_c, cfg.lr_c), pairs, a.split)           # reference run of the reward
    os.makedirs(a.out, exist_ok=True)
    np.savez_compressed(os.path.join(a.out, f"{a.dataset}_{a.split}_controller.npz"), **res)
    np.savez_compressed(os.path.join(a.out, f"{a.dataset}_{a.split}_reference.npz"), **ref)
    print(f"{'measure':12s} {'controller':>12s} {'reference':>12s}")
    for k in M.KEYS + M.HO_KEYS: print(f"{k:12s} {res[k].mean():12.4f} {ref[k].mean():12.4f}")
    print(f"seconds per 1000 pairs: {float(res['seconds']) * 1000 / len(res['content']):.1f}")
    for i, im in enumerate(res["images"]): Image.fromarray(im.transpose(1, 2, 0)).resize((256, 256), Image.BICUBIC).save(os.path.join(a.out, f"{a.dataset}_example_{i}.png"))
