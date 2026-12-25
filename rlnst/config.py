from dataclasses import dataclass
import torch

@dataclass
class Config:
    img: int = 64                      # side length of the working images
    T_total: int = 60                  # optimisation steps per image
    k_dec: int = 6                     # steps between two decisions of the controller
    G: int = 4                         # styles per content image (diversity is measured over this group)
    n_env: int = 16                    # content images per training rollout (x G pairs)
    n_val: int = 100                   # validation content images (x G pairs)
    n_test: int = 250                  # test content images (x G pairs)
    chunk: int = 50                    # content images per evaluation chunk
    n_qual: int = 6                    # number of example images that are stored
    rho_c: float = 1.5                 # starting point and centre of the action range: log ratio of style to content weight
    lr_c: float = 0.01                 # starting point and centre of the action range: Adam step size
    rho_lo: float = -2.5
    rho_hi: float = 6.0
    tv_w: float = 0.05                 # weight of the total-variation term
    adv_eps: float = 0.05              # reward
    lam_min: float = 1.0
    rew_scale: float = 10.0
    ppo_iters: int = 300               # PPO
    lr_ppo: float = 3e-4
    clip: float = 0.2
    gae_lambda: float = 0.95
    epochs: int = 4
    minibatches: int = 4
    ent_coef: float = 0.003
    vf_coef: float = 0.5
    max_grad: float = 0.5
    logstd_init: float = -0.7
    hid: int = 128
    ckpt_every: int = 10
    out: str = "runs"
    data_root: str = "data"
    pretrained: bool = True            # ImageNet weights of VGG19 and ResNet-18

    @property
    def D_DEC(self):
        return self.T_total // self.k_dec

cfg = Config()
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
