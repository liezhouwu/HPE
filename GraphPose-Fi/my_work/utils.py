"""Training helpers adapted from official_code/utils.py."""
import random

import numpy as np
import torch
from torch import nn


def setup_seed(seed=42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)


def param_groups_simple(model, lr=3e-4, wd=0.02, extra_no_decay_keywords=()):
    norm_types = (nn.BatchNorm1d, nn.BatchNorm2d, nn.LayerNorm, nn.GroupNorm)
    decay, no_decay = set(), set()

    for m in model.modules():
        if isinstance(m, norm_types):
            for p in m.parameters(recurse=False):
                if p.requires_grad:
                    no_decay.add(p)
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if (name.endswith(".bias") or p.ndim == 1 or any(k in name for k in extra_no_decay_keywords)):
            no_decay.add(p)
        elif p not in no_decay:
            decay.add(p)

    return [
        {'params': [p for p in model.parameters() if p in decay],    'lr': lr, 'weight_decay': wd},
        {'params': [p for p in model.parameters() if p in no_decay], 'lr': lr, 'weight_decay': 0.0},
    ]
