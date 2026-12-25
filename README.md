# RL-NST

Reinforcement learning control of an optimisation-based style transfer on a frozen VGG19.

An image is optimised for 60 Adam steps so that its relu4_1 features match the content image and its Gram matrices match the style image at relu1_1 to relu4_1. The ratio of style to content weight, the Adam step size and the four style-layer weights are normally fixed by hand. RL-NST lets a PPO policy set these six quantities for every image pair after every 6 steps. The VGG19 network is not changed or trained.

## Contents

| File | Purpose |
|---|---|
| `rlnst/config.py` | settings (image size, number of steps, PPO and reward parameters) |
| `rlnst/data.py` | CIFAR-10 and PlantVillage loading, sampling of content and style pairs |
| `rlnst/measures.py` | encoders, objective, evaluation measures, reward |
| `rlnst/controller.py` | reference run with fixed settings, PPO policy, controller |
| `rlnst/engine.py` | optimisation loop, evaluation, PPO training |
| `select_reference.py` | selects the fixed reference setting on validation pairs |
| `train.py` | trains a controller |
| `evaluate.py` | evaluates a controller on the test pairs |

## Requirements

Python 3.9 or later and the packages in `requirements.txt`. A GPU is recommended. The ImageNet weights of VGG19 and ResNet-18 are downloaded by torchvision on first use.

## Usage

1. Select the reference setting on the validation pairs (the reward is measured against it, and the controller starts there):

```
python select_reference.py --dataset cifar10
```

2. Train a controller with the selected values:

```
python train.py --dataset cifar10 --reference-rho 1.5 --reference-lr 0.01 --seed 0 --iters 300
```

3. Evaluate it on the test pairs:

```
python evaluate.py --dataset cifar10 --controller runs/cifar10_seed0/controller.pt
```

CIFAR-10 is downloaded automatically. For PlantVillage, pass the folder with the colour images through `--data-root`.

`evaluate.py` writes the per-pair measures of the controller and of the reference run to `results/`, prints the mean measures, and stores example images.

## Measures

Content loss (instance-normalised features at relu3_1 and relu4_1), style loss (relative mean and standard deviation distance over four layers), Gram loss (relative Frobenius distance), SSIM (11 x 11 Gaussian window), diversity (one minus the mean pairwise cosine similarity of the relu4_1 features of the outputs for the four styles of one content image), and two held-out measures computed with an ImageNet ResNet-18.

## Licence

MIT.
