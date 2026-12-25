"""Frozen encoders, the style transfer objective, the evaluation measures and the reward."""
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from torchvision import models
from .config import cfg, dev

KEYS = ["content", "style", "gram", "ssim", "div"]
LOWER = {"content", "style", "gram"}
HO_KEYS = ["ho_content", "ho_style"]

class VGG(nn.Module):
    """VGG19 up to relu4_1; returns the activations of relu1_1 ... relu4_1."""
    def __init__(s, pretrained=True):
        super().__init__()
        v = models.vgg19(weights=models.VGG19_Weights.IMAGENET1K_V1 if pretrained else None).features[:21].eval()
        for m in v.modules():
            if isinstance(m, nn.ReLU): m.inplace = False
        for p in v.parameters(): p.requires_grad = False
        s.sl = nn.ModuleList([v[:2], v[2:7], v[7:12], v[12:21]])
        s.register_buffer("m", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        s.register_buffer("s", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
    def forward(s, x):
        x = (x - s.m) / s.s; outs = []
        for l in s.sl: x = l(x); outs.append(x)
        return outs

class ResNetCheck(nn.Module):
    """ResNet-18 up to layer3; used only for the held-out measures."""
    def __init__(s, pretrained=True):
        super().__init__()
        r = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None).eval()
        for p in r.parameters(): p.requires_grad = False
        s.stem = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool); s.l1, s.l2, s.l3 = r.layer1, r.layer2, r.layer3
        s.register_buffer("m", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        s.register_buffer("s", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
    def forward(s, x):
        x = s.stem((x - s.m) / s.s); a = s.l1(x); b = s.l2(a); c = s.l3(b); return [a, b, c]

_ENC = {}
def ENC(x):
    if "vgg" not in _ENC: _ENC["vgg"] = VGG(cfg.pretrained).to(dev).eval()
    return _ENC["vgg"](x)
def HO(x):
    if "ho" not in _ENC: _ENC["ho"] = ResNetCheck(cfg.pretrained).to(dev).eval()
    return _ENC["ho"](x)

def cstats(f, eps=1e-5): return f.mean((2, 3), keepdim=True), (f.var((2, 3), keepdim=True) + eps).sqrt()
def gram(f): g = f.flatten(2); return g @ g.transpose(1, 2) / g.shape[2]

def m_content(fo, fc):
    return sum(((F.instance_norm(fo[l]) - F.instance_norm(fc[l])) ** 2).mean((1, 2, 3)) for l in (2, 3))
def m_style(fo, fs):
    d = 0
    for a, b in zip(fo, fs):
        ma, sa = cstats(a); mb, sb = cstats(b)
        d = d + (((ma - mb) ** 2).mean((1, 2, 3)) + ((sa - sb) ** 2).mean((1, 2, 3))) / ((mb ** 2).mean((1, 2, 3)) + (sb ** 2).mean((1, 2, 3)) + 1e-6)
    return d / len(fo)
def m_gram(fo, Gs):
    d = 0
    for a, Gb in zip(fo, Gs): d = d + ((gram(a) - Gb) ** 2).sum((1, 2)).sqrt() / ((Gb ** 2).sum((1, 2)).sqrt() + 1e-6)
    return d / len(fo)

_WIN = {}
def ssim(x, y, C1=0.01 ** 2, C2=0.03 ** 2):
    if "w" not in _WIN:
        g = torch.arange(11).float() - 5; g = torch.exp(-g ** 2 / (2 * 1.5 ** 2)); g = g / g.sum()
        _WIN["w"] = (g[:, None] * g[None, :]).expand(3, 1, 11, 11).contiguous().to(x.device)
    w = _WIN["w"]; mx, my = F.conv2d(x, w, groups=3), F.conv2d(y, w, groups=3)
    sxx, syy, sxy = F.conv2d(x * x, w, groups=3) - mx ** 2, F.conv2d(y * y, w, groups=3) - my ** 2, F.conv2d(x * y, w, groups=3) - mx * my
    return (((2 * mx * my + C1) * (2 * sxy + C2)) / ((mx ** 2 + my ** 2 + C1) * (sxx + syy + C2))).mean((1, 2, 3))

def group_div(f4, G):
    B = f4.shape[0]; v = F.normalize(f4.flatten(1), dim=1).view(B // G, G, -1)
    cs = torch.einsum("ngd,nhd->ngh", v, v); iu = torch.triu_indices(G, G, 1, device=f4.device)
    return (1 - cs[:, iu[0], iu[1]].mean(1)).repeat_interleave(G)

def ho_measure(x, c, s):
    fo, fc, fs = HO(x), HO(c), HO(s)
    content = ((F.instance_norm(fo[2]) - F.instance_norm(fc[2])) ** 2).mean((1, 2, 3)); d = 0
    for a, b in zip(fo, fs):
        ma, sa = cstats(a); mb, sb = cstats(b)
        d = d + (((ma - mb) ** 2).mean((1, 2, 3)) + ((sa - sb) ** 2).mean((1, 2, 3))) / ((mb ** 2).mean((1, 2, 3)) + (sb ** 2).mean((1, 2, 3)) + 1e-6)
    return dict(ho_content=content, ho_style=d / 3)

class Targets: pass
def make_targets(C, S):
    t = Targets(); t.c, t.s = C, S
    with torch.no_grad():
        t.fc, t.fs = ENC(C), ENC(S); t.Gs = [gram(f) for f in t.fs]
        sd = lambda fl: [torch.log(f.std((2, 3)).mean(1, keepdim=True) + 1e-4) for f in fl]
        t.desc = torch.cat(sd(t.fc) + sd(t.fs) + [torch.log(m_style(t.fc, t.fs) + 1e-4)[:, None], torch.log(m_gram(t.fc, t.Gs) + 1e-4)[:, None]], 1)
        t.fc4 = (t.fc[3] ** 2).mean((1, 2, 3)) + 1e-6
    return t

def obj_terms(fo, T):
    lc = ((fo[3] - T.fc[3]) ** 2).mean((1, 2, 3)) / T.fc4
    ls = torch.stack([((gram(fo[l]) - T.Gs[l]) ** 2).sum((1, 2)) / ((T.Gs[l] ** 2).sum((1, 2)) + 1e-6) for l in range(4)], 1)
    return lc, ls
def tv_term(x): return (x[:, :, 1:] - x[:, :, :-1]).abs().mean((1, 2, 3)) + (x[:, :, :, 1:] - x[:, :, :, :-1]).abs().mean((1, 2, 3))

def measure(x, T, G):
    fo = ENC(x); lc, ls = obj_terms(fo, T)
    return dict(content=m_content(fo, T.fc), style=m_style(fo, T.fs), gram=m_gram(fo, T.Gs), ssim=ssim(x, T.c), div=group_div(fo[3], G), lc_obj=lc, ls_obj=ls)
def sl(ms, a, B): return {k: v[a * B:(a + 1) * B] for k, v in ms.items()}

# ---- reward: advantage of the controlled run over the reference run on the same pair ----
def advantage_matrix(mr, mb):
    cols = []
    for k in KEYS:
        d = (mb[k] - mr[k]) if k in LOWER else (mr[k] - mb[k])
        cols.append((d / (mb[k].abs() + cfg.adv_eps)).clamp(-1, 1))
    return torch.stack(cols, 1)
def phi_from_adv(A): return A.mean(1) + cfg.lam_min * A.min(1).values
def phi_np(c, r):
    t = lambda d: {k: torch.as_tensor(np.asarray(d[k]), dtype=torch.float32) for k in KEYS}
    return phi_from_adv(advantage_matrix(t(c), t(r))).numpy()
