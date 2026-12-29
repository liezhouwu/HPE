"""BN-free spectral domain generalization and static geometric pose routing."""
import torch
from torch import nn
from torch.nn import functional as F


class CrossRoomMixStyle(nn.Module):
    def forward(self, x, rooms):
        if not self.training or rooms is None:
            return x
        valid = rooms[:, None] != rooms[None, :]
        partner = torch.rand(valid.shape, device=x.device).masked_fill(~valid, -1).argmax(1)
        # Beta(0.1, 0.1) equals the ratio of two independent Gamma(0.1, 1) draws.
        shape = torch.full((len(x), 1, 1, 1), .1, device=x.device)
        weight = torch.distributions.Beta(shape, shape).sample().to(x.dtype)
        mu = x.mean((2, 3), keepdim=True).detach()
        sd = (x.float().var((2, 3), unbiased=False, keepdim=True) + 1e-5).sqrt().detach().to(x.dtype)
        changed = (x-mu)/sd * (weight*sd + (1-weight)*sd[partner]) + weight*mu + (1-weight)*mu[partner]
        return torch.where(valid.any(1)[:, None, None, None], changed, x)


def augment(x):
    batch, _, freq, frames = x.shape
    gain = torch.randn(batch, 1, 5, device=x.device).clamp(-2, 2)*.20
    gain = F.interpolate(gain, size=freq, mode='linear', align_corners=True).exp()
    # Shift the physical spectrum before the sample-wise log normalization.
    x = torch.log1p(torch.expm1(x)*gain[..., None])
    shift = torch.randint(-3, 4, (batch, 1), device=x.device)
    times = (torch.arange(frames, device=x.device)[None, :] + shift) % frames
    return x.gather(-1, times[:, None, None, :].expand_as(x))


def mask_axis(x, axis, maximum):
    length = x.shape[axis]
    width = torch.randint(0, maximum+1, (len(x), 2, 1), device=x.device)
    start = (torch.rand(width.shape, device=x.device)*(length-width+1)).long()
    offsets = torch.arange(length, device=x.device) - start
    mask = ((offsets >= 0) & (offsets < width)).any(1)
    return x.masked_fill(mask[:, None, :, None] if axis == 2 else mask[:, None, None, :], 0.)


class SpectralBlock(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(cin, cout, 3, (stride, 1), 1, bias=False),
                                  nn.GroupNorm(8, cout), nn.SiLU(),
                                  nn.Conv2d(cout, cout, 3, padding=1, groups=cout, bias=False),
                                  nn.Conv2d(cout, cout, 1, bias=False), nn.GroupNorm(8, cout))
        self.skip = nn.Sequential(nn.AvgPool2d((stride, 1)), nn.Conv2d(cin, cout, 1, bias=False),
                                  nn.GroupNorm(8, cout))
        self.channel_gate = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(cout, cout//4, 1),
                                          nn.SiLU(), nn.Conv2d(cout//4, cout, 1), nn.Sigmoid())
        self.frequency_gate = nn.Conv2d(cout, 1, (3, 1), padding=(1, 0))

    def forward(self, x):
        h = self.conv(x)
        frequency = self.frequency_gate(h.mean(-1, keepdim=True)).sigmoid()
        return F.silu(self.skip(x) + h*self.channel_gate(h)*frequency)


class SpecDGRouter(nn.Module):
    def __init__(self, rel_protos, root_yz_protos, source_global_median_x, dg=True):
        super().__init__()
        rel = torch.as_tensor(rel_protos, dtype=torch.float32)
        yz = torch.as_tensor(root_yz_protos, dtype=torch.float32)
        if rel.shape != (27, 17, 3) or yz.shape != (27, 2) or torch.count_nonzero(rel[:, 0]):
            raise ValueError('Expected 27 geometric prototypes and zero relative pelvis')
        self.register_buffer('rel_protos', rel)
        self.register_buffer('root_yz_protos', yz)
        self.register_buffer('root_x', torch.as_tensor(source_global_median_x, dtype=torch.float32).reshape(()))
        self.dg = dg
        self.shallow = SpectralBlock(5, 32, 3)
        self.deep = nn.Sequential(SpectralBlock(32, 64, 2), SpectralBlock(64, 128, 4))
        self.mixstyle = CrossRoomMixStyle()
        self.temporal = nn.ModuleList(nn.Sequential(
            nn.Conv1d(128, 128, 3, dilation=d, padding=d, groups=128, bias=False),
            nn.Conv1d(128, 64, 1), nn.SiLU()) for d in (1, 2, 4))
        self.merge = nn.Linear(192, 128)
        self.attend = nn.TransformerEncoderLayer(128, 4, 384, dropout=.2, activation='gelu',
                                                 batch_first=True, norm_first=True)
        self.frame_norm = nn.LayerNorm(128)
        self.pool_score = nn.Sequential(nn.Linear(128, 64), nn.Tanh(), nn.Linear(64, 1))
        self.embed = nn.Sequential(nn.Linear(256, 128), nn.LayerNorm(128))
        self.classes = nn.Parameter(torch.empty(27, 128))
        nn.init.normal_(self.classes, std=.08)
        self.scale = 16.

    def encode(self, log_spectrum, rooms=None):
        x = augment(log_spectrum) if self.training and self.dg else log_spectrum
        # The cache already stores log1p(power). Clip around the per-band mean
        # and scale each channel/frequency bin using only the clip's time axis.
        x = x - x.mean(dim=-1, keepdim=True)
        sd = (x.square().mean(dim=-1, keepdim=True) + 1e-6).sqrt()
        x = (x/sd).clamp(-4., 4.)
        if self.training and self.dg:
            x = mask_axis(mask_axis(x, 2, 4), 3, 6)
        h = self.shallow(x)
        if self.dg:
            h = self.mixstyle(h, rooms)
        h = self.deep(h).squeeze(2)
        multiscale = torch.cat([branch(h) for branch in self.temporal], dim=1)
        seq = h.transpose(1, 2) + self.merge(multiscale.transpose(1, 2))
        seq = self.frame_norm(self.attend(seq)).float()
        weights = self.pool_score(seq).float().softmax(dim=1)
        mu = (seq*weights).sum(1)
        sigma = ((seq-mu[:, None]).square().mul(weights).sum(1) + 1e-6).sqrt()
        return F.normalize(self.embed(torch.cat((mu, sigma), dim=-1)).float(), dim=-1)

    def route(self, logits, temperatures=(1., 1., 1.)):
        # Geometry is computed in float32, including during mixed-precision training.
        with torch.autocast(logits.device.type, enabled=False):
            p, py, pz = [(logits.float()/t).softmax(-1) for t in temperatures]
            rel = (p @ self.rel_protos.flatten(1)).reshape(-1, 17, 3)
            root = torch.stack((self.root_x.expand(len(p)), py @ self.root_yz_protos[:, 0],
                                pz @ self.root_yz_protos[:, 1]), dim=-1)
            xyz = (rel+root[:, None]).unsqueeze(1).expand(-1, 50, -1, -1)
        return xyz, rel, root

    def forward(self, log_spectrum, rooms=None, temperatures=(1., 1., 1.)):
        semantic = self.encode(log_spectrum, rooms)
        logits = self.scale * (semantic @ F.normalize(self.classes, dim=1).T).float()
        xyz, rel, root = self.route(logits, temperatures)
        return dict(pred_xyz=xyz, logits=logits, semantic=semantic, pred_rel=rel, pred_root=root)


def supervised_contrast(semantic, actions, rooms):
    not_self = ~torch.eye(len(actions), dtype=torch.bool, device=actions.device)
    same = (actions[:, None] == actions[None, :]) & not_self
    cross = same & (rooms[:, None] != rooms[None, :])
    positives = torch.where(cross.any(1, keepdim=True), cross, same)
    # Exclude other same-action samples if they are not designated positives.
    keep = not_self & (~same | positives)
    similarity = (semantic @ semantic.T).float() / .12
    log_prob = similarity - similarity.masked_fill(~keep, -1e4).logsumexp(1, keepdim=True)
    count = positives.sum(1)
    per_sample = -(log_prob.masked_fill(~positives, 0.).sum(1) / count.clamp_min(1))
    return per_sample.sum() / (count > 0).sum().clamp_min(1)


def loss(out, actions, rooms, gt):
    logits = out['logits'] - (16. * .10)*F.one_hot(actions, 27)
    ce = F.cross_entropy(logits, actions, label_smoothing=.05)
    con = supervised_contrast(out['semantic'], actions, rooms)
    rel = gt - gt[:, :, :1]
    mpjpe = torch.linalg.vector_norm(out['pred_rel'][:, None]-rel, dim=-1).mean()
    root_l1 = (out['pred_root'][:, None, 1:]-gt[:, :, 0, 1:]).abs().mean()
    return ce + .10*con + (mpjpe + root_l1)/100.
