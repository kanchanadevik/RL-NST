import os
import numpy as np
import torch
import torch.nn.functional as F
from .config import cfg, dev

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp")

def up(x):
    return F.interpolate(x.float() / 255, size=cfg.img, mode="bilinear", align_corners=False).clamp(0, 1)

def load_cifar10():
    from torchvision import datasets
    tr = datasets.CIFAR10(cfg.data_root, train=True, download=True)
    te = datasets.CIFAR10(cfg.data_root, train=False, download=True)
    f = lambda d: torch.from_numpy(d.data).permute(0, 3, 1, 2).contiguous()
    tr_all, test = f(tr), f(te)
    n = len(tr_all)
    return tr_all[:n - 5000], tr_all[n - 5000:], test        # train (45,000), validation pool (5,000), test pool (10,000)

def _collect(root):
    allp, colp = [], []
    for r, _, fs in os.walk(root):
        for f in fs:
            if f.lower().endswith(IMG_EXT):
                p = os.path.join(r, f); allp.append(p)
                if "grayscale" not in p.lower() and "segmented" not in p.lower():
                    colp.append(p)
    return colp if len(colp) >= 1000 else allp

def load_plantvillage(root, n_images=24000, n_val_pool=2000, n_test_pool=2000, seed=2026):
    from PIL import Image
    from concurrent.futures import ThreadPoolExecutor
    paths = _collect(root)
    if len(paths) < 3000:
        raise RuntimeError(f"only {len(paths)} images were found under {root}")
    sel = np.random.RandomState(seed).choice(len(paths), min(n_images, len(paths)), replace=False)
    def read(p):
        try:
            return np.asarray(Image.open(p).convert("RGB").resize((cfg.img, cfg.img), Image.BILINEAR), dtype=np.uint8)
        except Exception:
            return None
    with ThreadPoolExecutor(max_workers=4) as ex:
        arrs = [a for a in ex.map(read, [paths[i] for i in sel]) if a is not None]
    x = torch.from_numpy(np.stack(arrs)).permute(0, 3, 1, 2).contiguous()
    n = len(x)
    return x[:n - n_val_pool - n_test_pool], x[n - n_val_pool - n_test_pool:n - n_test_pool], x[n - n_test_pool:]

def load_dataset(name, root=None):
    if name == "cifar10":
        tr, va, te = load_cifar10()
    elif name == "plantvillage":
        if root is None:
            raise ValueError("--data-root must point to the PlantVillage image folder")
        tr, va, te = load_plantvillage(root)
    else:
        raise ValueError(name)
    return tr.to(dev), va.to(dev), te.to(dev)

def make_pairs(pool_n, n, G, seed):
    r = np.random.RandomState(seed)
    ci = r.choice(pool_n, n, replace=False)
    si = np.empty((n, G), dtype=np.int64)
    for i in range(n):
        cand = [c for c in r.choice(pool_n, G + 1, replace=False) if c != ci[i]][:G]
        si[i] = cand
    return ci, si

def get_batch(pool, ci, si):
    G = si.shape[1]
    C = up(pool[torch.as_tensor(ci, device=dev)]).repeat_interleave(G, 0)
    S = up(pool[torch.as_tensor(si.reshape(-1), device=dev)])
    return C, S

def make_eval_pairs(valp, testp):
    pairs = {}
    for split, pool, n, seed in [("val", valp, cfg.n_val, 11), ("test", testp, cfg.n_test, 22)]:
        ci, si = make_pairs(len(pool), n, cfg.G, seed)
        pairs[split] = dict(pool=pool, ci=ci, si=si)
    return pairs
