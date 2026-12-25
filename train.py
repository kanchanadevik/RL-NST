"""Trains the RL controller.   python train.py --dataset cifar10 --reference-rho 1.5 --reference-lr 0.01 --seed 0"""
import argparse, os
from rlnst.config import cfg
from rlnst.data import load_dataset
from rlnst.controller import Fixed
from rlnst.engine import train_rl

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["cifar10", "plantvillage"], default="cifar10")
    ap.add_argument("--data-root", default=None, help="image folder of PlantVillage (colour images)")
    ap.add_argument("--reference-rho", type=float, default=1.5, help="log style-to-content ratio of the reference run (see select_reference.py)")
    ap.add_argument("--reference-lr", type=float, default=0.01, help="Adam step size of the reference run")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--iters", type=int, default=cfg.ppo_iters)
    ap.add_argument("--out", default="runs")
    a = ap.parse_args()
    cfg.rho_c, cfg.lr_c = a.reference_rho, a.reference_lr          # the controller starts at, and is centred on, the reference setting
    train_pool, _, _ = load_dataset(a.dataset, a.data_root)
    ref = lambda: Fixed(a.reference_rho, a.reference_lr)
    train_rl(train_pool, ref, a.seed, a.iters, os.path.join(a.out, f"{a.dataset}_seed{a.seed}"))
