"""
Run a Small Research Study: Does the Learning Rate Transfer?

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - build_mlp
# ---- provided: the task for the study (do not edit)
import math
from typing import Literal

import numpy as np
import torch
import torch.nn as nn

D_IN, D_OUT, BASE_WIDTH = 16, 4, 16


def load_task(n_train: int = 2048, n_val: int = 1024, seed: int = 0):
    """Inputs and noisy outputs of a fixed random teacher network: (X_train, Y_train, X_val, Y_val)."""
    g = torch.Generator().manual_seed(seed)
    X = torch.randn(n_train + n_val, D_IN, generator=g)
    W1 = torch.randn(D_IN, 64, generator=g) / math.sqrt(D_IN)
    W2 = torch.randn(64, 64, generator=g) / math.sqrt(64)
    W3 = torch.randn(64, D_OUT, generator=g) / math.sqrt(64)
    Y = torch.tanh(torch.tanh(X @ W1 * 2) @ W2 * 2) @ W3
    Y = Y + 0.1 * torch.randn(Y.shape, generator=g)
    return X[:n_train], Y[:n_train], X[n_train:], Y[n_train:]


def build_mlp(width: int, param: Literal['sp', 'mup'], seed: int, base_width: int = BASE_WIDTH):
    """A 3-hidden-layer ReLU MLP initialized under the standard parametrization or muP."""

    if param not in ['sp', 'mup']:
        raise ValueError

    torch.manual_seed(seed)

    m = nn.Sequential(
        nn.Linear(D_IN, width, bias=False),
        nn.ReLU(),
        nn.Linear(width, width, bias=False),
        nn.ReLU(),
        nn.Linear(width, width, bias=False),
        nn.ReLU(),
        nn.Linear(width, D_OUT, bias=False),
    )

    nn.init.normal_(m[0].weight, std=1 / np.sqrt(D_IN))
    nn.init.normal_(m[2].weight, std=1 / np.sqrt(width))
    nn.init.normal_(m[4].weight, std=1 / np.sqrt(width))
    nn.init.normal_(
        m[6].weight,
        std=(
            1 / np.sqrt(width)
            if param == 'sp'
            else 1 / np.sqrt(width) * np.sqrt(base_width / width)
        ),
    )

    return m

# Step 2 - make_optimizer
def make_optimizer(
    model: nn.Module, lr: float, param: Literal['sp', 'mup'], base_width: int = BASE_WIDTH
):
    """Adam with the input layer in one group and the other weights, scaled for muP, in another."""

    if param not in ['sp', 'mup']:
        raise ValueError

    return torch.optim.Adam(
        [
            {'params': [model[0].weight], 'lr': lr},
            {
                'params': [m.weight for m in model[1:] if isinstance(m, nn.Linear)],
                'lr': lr if param == 'sp' else lr * base_width / model[0].out_features,
            },
        ]
    )

# Step 3 - coord_check
import torch.nn.functional as F
from torch import Tensor


def coord_check(
    param: Literal['sp', 'mup'],
    widths: list[int],
    data: tuple[Tensor, Tensor, Tensor, Tensor],
    lr: float = 2**-10,
    steps: int = 1,
    seed: int = 0,
):
    """{width: RMS change of the output on X_val[:256] after `steps` Adam steps on X_train[:128]}."""

    X_train, Y_train, X_val, Y_val = data

    change: dict[int, float] = dict()
    for width in widths:
        m = build_mlp(width, param, seed)
        opt = make_optimizer(m, lr, param)

        with torch.inference_mode():
            before = m(X_val[:256])

        for _ in range(steps):
            opt.zero_grad()
            F.mse_loss(m(X_train[:128]), Y_train[:128]).backward()
            opt.step()

        with torch.inference_mode():
            after = m(X_val[:256])

        change[width] = torch.sqrt(F.mse_loss(after, before)).item()

    return change

# Step 4 - train_run
def train_run(
    width: int,
    param: Literal['sp', 'mup'],
    lr: float,
    seed: int,
    data: tuple[Tensor, Tensor, Tensor, Tensor],
    steps: int = 300,
    batch_size: int = 128,
):
    """Train one model; return val_loss, per_example losses, diverged and steps_done."""

    X_train, Y_train, X_val, Y_val = data
    n_train = len(X_train)

    m = build_mlp(width, param, seed)
    opt = make_optimizer(m, lr, param)

    g = torch.Generator().manual_seed(1000 + seed)

    for i in range(steps):
        opt.zero_grad()
        idx = torch.randint(0, n_train, (batch_size,), generator=g)
        x = X_train[idx]
        y = Y_train[idx]
        loss = F.mse_loss(m(x), y)
        if not torch.isfinite(loss) or loss > 100:
            return {
                'val_loss': None,
                'per_example': None,
                'diverged': True,
                'steps_done': i,
            }
        loss.backward()
        opt.step()

    with torch.inference_mode():
        per_example = F.mse_loss(m(X_val), Y_val, reduction='none').mean(dim=-1)
    val_loss = per_example.mean().item()

    diverged = not torch.all(torch.isfinite(per_example))

    return {
        'val_loss': None if diverged else val_loss,
        'per_example': None if diverged else per_example.numpy(),
        'diverged': diverged,
        'steps_done': steps,
    }

# Step 5 - lr_sweep
def lr_sweep(
    params: list[Literal['sp', 'mup']],
    widths: list[int],
    lrs: list[float],
    seeds: list[int],
    data: tuple[Tensor, Tensor, Tensor, Tensor],
    steps: int = 300,
    batch_size: int = 128,
):
    """One row per (param, width, lr, seed) run, in that loop order."""

    def drop(d: dict):
        del d['steps_done']
        return d

    return [
        drop(train_run(width, param, lr, seed, data, steps, batch_size))
        | {'param': param, 'width': width, 'lr': lr, 'seed': seed}
        for param in params
        for width in widths
        for lr in lrs
        for seed in seeds
    ]

# Step 6 - summarize
from collections import defaultdict


def summarize(rows: list[dict]):
    """{(param, width): [one point per lr, sorted by lr]} with mean, std, n and diverged."""

    s = defaultdict(lambda: defaultdict(list))
    for row in rows:
        s[(row['param'], row['width'])][row['lr']].append(row)
    for k, lr_dict in s.items():
        lr_list = []
        for lr, rows in lr_dict.items():
            n = len(rows)
            val_losses = [row['val_loss'] for row in rows]
            if None in val_losses:
                mean = None
                std = None
            else:
                mean = float(round(np.mean(val_losses), 4))
                std = None if n < 2 else float(round(np.std(val_losses, ddof=1), 4))
            diverged = any(row['diverged'] for row in rows)
            lr_list.append({'lr': lr, 'mean': mean, 'std': std, 'n': n, 'diverged': diverged})
        s[k] = sorted(lr_list, key=lambda d: d['lr'])
    return dict(s)

# Step 7 - best_lr
def best_lr(points: list[dict]):
    """The grid minimum and a parabola-vertex estimate of the best log2 learning rate."""

    i = min(
        (i for i, p in enumerate(points) if not p['diverged']),
        key=lambda i: (points[i]['mean'], points[i]['lr']),
        default=None,
    )

    if i is None:
        return {
            'grid_lr': None,
            'log2_lr': None,
            'status': 'all diverged',
        }

    grid_lr = points[i]['lr']

    if i == 0 or i == len(points) - 1 or points[i - 1]['diverged'] or points[i + 1]['diverged']:
        return {
            'grid_lr': grid_lr,
            'log2_lr': math.log2(grid_lr),
            'status': 'edge',
        }

    a, b, c = np.polyfit(
        [math.log2(points[i]['lr']) for i in range(i - 1, i + 2)],
        [points[i]['mean'] for i in range(i - 1, i + 2)],
        2,
    )
    return {
        'grid_lr': grid_lr,
        'log2_lr': float(round(-b / 2 / a, 3)),
        'status': 'fit',
    }

# Step 8 - paired_penalty (not yet solved)
# TODO: implement

# Step 9 - stability_edge (not yet solved)
# TODO: implement

# Step 10 - lr_width_fit (not yet solved)
# TODO: implement

# Step 11 - transfer_study (not yet solved)
# TODO: implement

# Step 12 - write_conclusion (not yet solved)
# TODO: implement

