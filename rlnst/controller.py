"""Settings controllers: the fixed reference run and the PPO policy that sets ratio, step size and layer weights."""
import torch, torch.nn as nn, torch.nn.functional as F
from .config import cfg, dev

class Fixed:
    """Plain VGG19 style transfer with fixed settings and equal style-layer weights. It is the reference run of the reward."""
    def __init__(s, rho, lr): s.rho, s.lr = float(rho), float(lr)
    def decide(s, d, ms, ctx):
        n = ms["content"].shape[0]
        return torch.full((n,), s.rho, device=dev), torch.full((n,), s.lr, device=dev), torch.full((n, 4), 0.25, device=dev)

OBS_DIM, ACT_DIM = 29, 6

def build_obs(d, ms, prev, rho, lr, wl, desc):
    n = rho.shape[0]; lg = lambda v: torch.log(v + 1e-4)
    lcl, lsl = lg(ms["lc_obj"]), lg(ms["ls_obj"])
    if prev is None: dlc, dls = torch.zeros(n, device=dev), torch.zeros(n, device=dev)
    else: dlc, dls = lcl - lg(prev["lc_obj"]), lsl.mean(1) - lg(prev["ls_obj"]).mean(1)
    obs = torch.cat([torch.full((n, 1), d / cfg.D_DEC, device=dev), rho[:, None] / 3, torch.log(lr / cfg.lr_c)[:, None], wl * 4 - 1,
                     lg(ms["content"])[:, None], lcl[:, None], lsl, dlc[:, None], dls[:, None], ms["ssim"][:, None], ms["div"][:, None],
                     lg(ms["style"])[:, None], lg(ms["gram"])[:, None], desc], 1)
    assert obs.shape[1] == OBS_DIM, obs.shape
    return obs

def mlp(i, o, h, last_scale=1.0):
    net = nn.Sequential(nn.Linear(i, h), nn.Tanh(), nn.Linear(h, h), nn.Tanh(), nn.Linear(h, o))
    with torch.no_grad(): net[-1].weight.mul_(last_scale); net[-1].bias.zero_()
    return net

class Policy(nn.Module):
    def __init__(s):
        super().__init__()
        s.pi = mlp(OBS_DIM, ACT_DIM, cfg.hid, 0.01); s.vf = mlp(OBS_DIM, 1, cfg.hid, 1.0)
        s.logstd = nn.Parameter(torch.full((ACT_DIM,), cfg.logstd_init))
        s.register_buffer("mean", torch.zeros(OBS_DIM)); s.register_buffer("var", torch.ones(OBS_DIM)); s.register_buffer("count", torch.tensor(1e-4))
    def norm_obs(s, obs, update):
        if update:
            bm, bv, bn = obs.mean(0), obs.var(0, unbiased=False), obs.shape[0]; tot = s.count + bn; dlt = bm - s.mean
            s.mean.copy_(s.mean + dlt * bn / tot); s.var.copy_((s.var * s.count + bv * bn + dlt ** 2 * s.count * bn / tot) / tot); s.count.copy_(tot)
        return ((obs - s.mean) / (s.var + 1e-6).sqrt()).clamp(-5, 5)
    def dist(s, xn): return s.pi(xn), s.logstd.exp()
    def logp_ent(s, mu, std, u):
        lp = (-0.5 * ((u - mu) / std) ** 2 - s.logstd - 0.9189385).sum(1)
        ent = (0.5 + 0.9189385 + s.logstd).sum().expand(u.shape[0])
        return lp, ent
    @torch.no_grad()
    def act(s, obs, stochastic, update):
        xn = s.norm_obs(obs, update); mu, std = s.dist(xn)
        u = mu + std * torch.randn_like(mu) if stochastic else mu
        return xn, u, s.logp_ent(mu, std, u)[0], s.vf(xn).squeeze(-1)
    def evaluate(s, xn, u):
        mu, std = s.dist(xn); lp, ent = s.logp_ent(mu, std, u); return lp, ent, s.vf(xn).squeeze(-1)

class RLController:
    """Sets the log ratio (incremental), the step size and the four layer weights at every decision point."""
    def __init__(s, pol, train): s.pol, s.train, s.traj, s.prev = pol, train, [], None
    def decide(s, d, ms, ctx):
        n = ms["content"].shape[0]
        if d == 0:
            s.rho = torch.full((n,), cfg.rho_c, device=dev); s.lr = torch.full((n,), cfg.lr_c, device=dev); s.wl = torch.full((n, 4), 0.25, device=dev); s.prev = None
        obs = build_obs(d, ms, s.prev, s.rho, s.lr, s.wl, ctx["desc"])
        xn, u, lp, v = s.pol.act(obs, s.train, s.train)
        a = u.clamp(-1, 1)
        s.rho = (s.rho + 0.6 * a[:, 0]).clamp(cfg.rho_lo, cfg.rho_hi); s.lr = cfg.lr_c * torch.exp(1.1 * a[:, 1]); s.wl = F.softmax(1.5 * a[:, 2:6], dim=1)
        if s.train: s.traj.append((xn, u, lp, v))
        s.prev = ms
        return s.rho, s.lr, s.wl

def ppo_update(pol, opt, xn, u, lp_old, adv, ret):
    N = xn.shape[0]; adv = (adv - adv.mean()) / (adv.std() + 1e-8); st = dict(pi=0., vf=0., kl=0., n=0)
    for _ in range(cfg.epochs):
        for mb in torch.randperm(N, device=dev).chunk(cfg.minibatches):
            lp, ent, v = pol.evaluate(xn[mb], u[mb]); ratio = (lp - lp_old[mb]).exp()
            lpi = -torch.min(ratio * adv[mb], ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * adv[mb]).mean()
            lv = F.mse_loss(v, ret[mb]); loss = lpi + cfg.vf_coef * lv - cfg.ent_coef * ent.mean()
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(pol.parameters(), cfg.max_grad); opt.step()
            st["pi"] += lpi.item(); st["vf"] += lv.item(); st["kl"] += (lp_old[mb] - lp).mean().item(); st["n"] += 1
    return {k: st[k] / st["n"] for k in ("pi", "vf", "kl")}

def save_policy(pol, path, **extra): torch.save(dict(sd=pol.state_dict(), rho_c=cfg.rho_c, lr_c=cfg.lr_c, **extra), path)
def load_policy(path):
    z = torch.load(path, map_location=dev); pol = Policy().to(dev); pol.load_state_dict(z["sd"])
    cfg.rho_c, cfg.lr_c = z["rho_c"], z["lr_c"]          # the centre of the action range is part of the trained controller
    return pol.eval()
