"""Same-input SpecCNN ablations; all normalization is per instance."""
import torch
from torch import nn

ARMS = ('spec_gn_mix', 'freqtime_base', 'freqtime_mix')


class ChannelGate(nn.Sequential):
    def __init__(self):
        super().__init__(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(5, 16),
                         nn.GELU(), nn.Linear(16, 5), nn.Sigmoid())

    def forward(self, x):
        return x * super().forward(x)[:, :, None, None]


class MixStyle(nn.Module):
    def __init__(self, p=.5, alpha=.1):
        super().__init__()
        self.p, self.alpha = p, alpha

    @staticmethod
    def partners(rooms):
        # Every sample gets a cross-room partner if another room is present.
        b = len(rooms)
        other = rooms[:, None] != rooms[None, :]
        possible = torch.where(other.any(1, keepdim=True), other,
                               ~torch.eye(b, device=rooms.device, dtype=torch.bool))
        # With a single room choose a random derangement, not self-pairs.
        order = torch.randperm(b, device=rooms.device)
        fallback = torch.empty_like(order)
        fallback[order] = order.roll(1)
        choice = torch.rand((b, b), device=rooms.device).masked_fill(~possible, -1).argmax(1)
        return torch.where(other.any(1), choice, fallback)

    def forward(self, x, rooms=None):
        if not self.training or len(x) < 2 or self.p == 0:
            return x
        if rooms is None or rooms.shape != (len(x),):
            raise ValueError('MixStyle training requires one source-room ID per clip')
        # Python scalar draw avoids synchronizing a CUDA tensor on the hot path.
        import random
        if random.random() >= self.p:
            return x
        idx = self.partners(rooms)
        mu = x.mean((2, 3), keepdim=True).detach()
        sd = (x.var((2, 3), correction=0, keepdim=True) + 1e-6).sqrt().detach()
        a = x.new_full((len(x), 1, 1, 1), self.alpha)
        lam = torch.distributions.Beta(a, a).sample()
        return ((x-mu)/sd) * (lam*sd + (1-lam)*sd[idx]) + lam*mu + (1-lam)*mu[idx]


def conv2(a, b, kernel, padding=0):
    return nn.Sequential(nn.Conv2d(a, b, kernel, padding=padding, bias=False), nn.GroupNorm(8, b), nn.GELU())


class SpecGNMix(nn.Module):
    def __init__(self, dropout):
        super().__init__()
        self.gate = ChannelGate()
        self.blocks = nn.ModuleList([nn.Sequential(conv2(a, b, 3, 1), pool) for a, b, pool in
                                    [(5, 24, nn.MaxPool2d(2)), (24, 48, nn.MaxPool2d(2)),
                                     (48, 64, nn.AdaptiveAvgPool2d(1))]])
        self.style = nn.ModuleList([MixStyle(), MixStyle()])
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(64, 27))

    def forward(self, x, rooms=None):
        x = self.gate(x)
        for block, style in zip(self.blocks, self.style):
            x = style(block(x), rooms)
        return self.head(self.blocks[-1](x))


class SeparableStage(nn.Module):
    def __init__(self, a, b, pool):
        super().__init__()
        self.freq = conv2(a, b, (3, 1), (1, 0))
        self.time = nn.Sequential(nn.Conv2d(b, b, (1, 3), padding=(0, 1), bias=False), nn.GroupNorm(8, b))
        self.skip = nn.Sequential(nn.Conv2d(a, b, 1, bias=False), nn.GroupNorm(8, b))
        self.out = nn.Sequential(nn.GELU(), nn.MaxPool2d(pool))

    def forward(self, x):
        return self.out(self.time(self.freq(x)) + self.skip(x))


class TemporalBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.branches = nn.ModuleList([nn.Conv1d(64, 64, 3, padding=d, dilation=d, groups=64, bias=False)
                                       for d in (1, 2, 4)])
        self.project = nn.Sequential(nn.Conv1d(192, 96, 1, bias=False), nn.GELU(),
                                     nn.Conv1d(96, 64, 1, bias=False), nn.GroupNorm(8, 64), nn.GELU())

    def forward(self, x):
        return x + self.project(torch.cat([branch(x) for branch in self.branches], dim=1))


class FreqTimeNet(nn.Module):
    def __init__(self, dropout, mix):
        super().__init__()
        self.stem = nn.Sequential(ChannelGate(), conv2(5, 24, 1))
        self.freq_pos = nn.Parameter(torch.empty(1, 24, 24, 1))
        nn.init.normal_(self.freq_pos, std=.02)
        self.stage1 = SeparableStage(24, 32, (2, 2))
        self.stage2 = SeparableStage(32, 48, (2, 1))
        self.style = nn.ModuleList([MixStyle(), MixStyle()]) if mix else None
        self.freq_project = nn.Sequential(nn.GroupNorm(8, 288), nn.Conv1d(288, 64, 1))
        self.band_score = nn.Sequential(nn.Conv2d(48, 32, 1), nn.GELU(), nn.Conv2d(32, 1, 1))
        self.band_bias = nn.Parameter(torch.zeros(1, 1, 6, 1))
        self.value = nn.Conv2d(48, 64, 1)
        self.temporal = nn.Sequential(TemporalBlock(), TemporalBlock())
        self.time_score = nn.Conv1d(64, 1, 1)
        self.segment = nn.Linear(64, 16)
        self.head = nn.Sequential(nn.LayerNorm(176), nn.Dropout(dropout), nn.Linear(176, 27))

    def forward(self, x, rooms=None):
        x = self.stage1(self.stem(x) + self.freq_pos)
        if self.style is not None:
            x = self.style[0](x, rooms)
        x = self.stage2(x)
        if self.style is not None:
            x = self.style[1](x, rooms)
        weights = (self.band_score(x) + self.band_bias).softmax(dim=2)
        x = self.freq_project(x.flatten(1, 2)) + (weights * self.value(x)).sum(2)
        x = self.temporal(x)
        w = self.time_score(x).softmax(dim=2)
        mu = (x*w).sum(2)
        sd = (w*(x-mu.unsqueeze(2)).square()).sum(2).add(1e-6).sqrt()
        pyramid = [self.segment(s.mean(2)) for s in x.tensor_split(3, dim=2)]
        return self.head(torch.cat([mu, sd, *pyramid], dim=1))


def make_model(arm, dropout):
    if arm == ARMS[0]:
        return SpecGNMix(dropout)
    if arm in ARMS[1:]:
        return FreqTimeNet(dropout, mix=arm == ARMS[2])
    raise ValueError(f'Unknown arm {arm!r}')
