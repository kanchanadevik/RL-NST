"""Optimisation of the output image, evaluation on a set of pairs, and PPO training of the controller."""
import os, time
import numpy as np, pandas as pd
import torch
from .config import cfg, dev
from . import measures as M
from .data import get_batch, make_pairs
from .controller import Policy, RLController, ppo_update, save_policy, OBS_DIM, ACT_DIM

def run_arms(C, S, G, arms):
    """Style transfer for several controllers at once (arm-major stacking). Returns the final images, the measures at every
    decision point (D + 1 entries), the settings used at every decision and the targets."""
    D = cfg.D_DEC; A, B = len(arms), C.shape[0]
    Cc, Ss = C.repeat(A, 1, 1, 1), S.repeat(A, 1, 1, 1); T = M.make_targets(Cc, Ss)
    x = Cc.clone().requires_grad_(True); m1 = torch.zeros_like(Cc); m2 = torch.zeros_like(Cc)
    mh, sh, t = [], [], 0
    for d in range(D):
        with torch.no_grad(): ms = M.measure(x.detach(), T, G)
        mh.append(ms)
        sets = [arm.decide(d, M.sl(ms, a, B), dict(D=D, desc=T.desc[a * B:(a + 1) * B])) for a, arm in enumerate(arms)]
        rho, lr, wl = (torch.cat([s_[i] for s_ in sets]) for i in range(3)); sh.append((rho, lr, wl))
        for _ in range(cfg.k_dec):
            t += 1
            fo = M.ENC(x); lc, ls = M.obj_terms(fo, T)
            loss = (lc + rho.exp() * (ls * wl).sum(1) + cfg.tv_w * M.tv_term(x)).sum()
            g, = torch.autograd.grad(loss, x)
            with torch.no_grad():                                   # Adam update with one step size per image
                m1.mul_(0.9).add_(g, alpha=0.1); m2.mul_(0.999).addcmul_(g, g, value=0.001)
                x.sub_(lr.view(-1, 1, 1, 1) * (m1 / (1 - 0.9 ** t)) / ((m2 / (1 - 0.999 ** t)).sqrt() + 1e-8)); x.clamp_(0, 1)
    with torch.no_grad(): mh.append(M.measure(x.detach(), T, G))
    return x.detach(), mh, sh, T

def evaluate_controller(make_ctrl, pairs, split):
    """Runs one controller on the pairs of a split and returns the per-pair measures, the settings and a few example images."""
    P = pairs[split]; nC = len(P["ci"]); G = cfg.G; res = {k: [] for k in M.KEYS + M.HO_KEYS}; traj, qual = [], []; t0 = time.time()
    qi = [i * G for i in range(cfg.n_qual)]
    for a in range(0, nC, cfg.chunk):
        cs = slice(a, min(a + cfg.chunk, nC)); C, S = get_batch(P["pool"], P["ci"][cs], P["si"][cs])
        x, mh, sh, T = run_arms(C, S, G, [make_ctrl()])
        for k in M.KEYS: res[k].append(mh[-1][k].cpu())
        with torch.no_grad(): ho = M.ho_measure(x, C, S)
        for k in M.HO_KEYS: res[k].append(ho[k].cpu())
        traj.append(torch.stack([torch.cat([r_[:, None], l_[:, None], w_], 1) for r_, l_, w_ in sh], 1).cpu())
        off = a * G; loc = [i - off for i in qi if off <= i < off + len(C)]
        if loc: qual.append((x[loc].cpu() * 255).round().to(torch.uint8))
    if dev.type == "cuda": torch.cuda.synchronize()
    out = {k: torch.cat(v).numpy().astype(np.float64) for k, v in res.items()}
    out["traj"] = torch.cat(traj).numpy().astype(np.float32)
    out["images"] = torch.cat(qual).numpy() if qual else np.zeros((0, 3, cfg.img, cfg.img), np.uint8)
    out["seconds"] = np.array(time.time() - t0)
    return out

def train_rl(train_pool, reference, seed, iters, out_dir):
    """Trains one controller with PPO against the reference run. Resumable from the checkpoint."""
    D = cfg.D_DEC; os.makedirs(out_dir, exist_ok=True)
    ck, logp = f"{out_dir}/controller_ckpt.pt", f"{out_dir}/training_log.csv"
    torch.manual_seed(seed * 7919 + 1); pol = Policy().to(dev); opt = torch.optim.Adam(pol.parameters(), lr=cfg.lr_ppo); it0, log = 0, []
    if os.path.exists(ck):
        z = torch.load(ck, map_location=dev); pol.load_state_dict(z["sd"]); opt.load_state_dict(z["opt"]); it0, log = z["it"], z["log"]
    B = cfg.n_env * cfg.G; t_start = time.time()
    for it in range(it0, iters):
        t0 = time.time(); pol.train(); torch.manual_seed(seed * 100003 + it)
        ci, si = make_pairs(len(train_pool), cfg.n_env, cfg.G, seed * 100003 + it); C, S = get_batch(train_pool, ci, si)
        rl = RLController(pol, True); x, mh, sh, T = run_arms(C, S, cfg.G, [rl, reference()])
        phis = [M.phi_from_adv(M.advantage_matrix(M.sl(m, 0, B), M.sl(m, 1, B))) for m in mh]
        r = torch.stack([phis[d + 1] - phis[d] for d in range(D)]) * cfg.rew_scale                      # (D, B), telescopes to rew_scale * phi_D
        xn = torch.stack([t_[0] for t_ in rl.traj]); u = torch.stack([t_[1] for t_ in rl.traj]); lp = torch.stack([t_[2] for t_ in rl.traj]); v = torch.stack([t_[3] for t_ in rl.traj])
        adv = torch.zeros_like(r); last = torch.zeros(B, device=dev)
        for d in reversed(range(D)):
            nv = v[d + 1] if d + 1 < D else torch.zeros(B, device=dev)
            last = r[d] + nv - v[d] + cfg.gae_lambda * last; adv[d] = last
        ret = adv + v
        st = ppo_update(pol, opt, xn.reshape(-1, OBS_DIM), u.reshape(-1, ACT_DIM), lp.reshape(-1), adv.reshape(-1), ret.reshape(-1))
        A = M.advantage_matrix(M.sl(mh[-1], 0, B), M.sl(mh[-1], 1, B)).mean(0)
        row = dict(it=it + 1, phi=float(phis[-1].mean()), **{f"adv_{k}": float(A[i]) for i, k in enumerate(M.KEYS)}, std=float(pol.logstd.detach().exp().mean()), secs=round(time.time() - t0, 2), **st); log.append(row)
        if (it + 1) % cfg.ckpt_every == 0 or it + 1 == iters:
            torch.save(dict(sd=pol.state_dict(), opt=opt.state_dict(), it=it + 1, log=log), ck); pd.DataFrame(log).to_csv(logp, index=False)
        if (it + 1) % 10 == 0 or it + 1 == iters:
            print(f"[{(time.time() - t_start) / 60:6.1f} min] iteration {it + 1}/{iters} | potential {np.mean([l['phi'] for l in log[-10:]]):+.4f} | " +
                  " ".join(f"{k} {np.mean([l['adv_' + k] for l in log[-10:]]):+.3f}" for k in M.KEYS), flush=True)
    pd.DataFrame(log).to_csv(logp, index=False)
    torch.save(dict(sd=pol.state_dict(), opt=opt.state_dict(), it=len(log), log=log), ck)
    save_policy(pol, f"{out_dir}/controller.pt", iterations=len(log))
    return pol.eval()
