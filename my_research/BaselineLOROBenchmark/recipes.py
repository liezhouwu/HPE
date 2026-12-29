"""Isolated, source-only recipes wrapping the existing MM-Fi model modules."""
import importlib
import math
import sys
from dataclasses import dataclass
import numpy as np
import torch
from loro_splits import BENCH, guard_path

@dataclass(frozen=True)
class Stage:
    name: str
    epochs: int
    batch: int
    micro: int
    lr: float
    optim: str
    loss: str
    frames: int = 297
    interval: int = 5
    steps: int = 0
    precision: str = 'float32'
    schedule: str = ''
    decay: float = 0.

REPO = dict(metafipp='MetaFi++', hpeli='HPE-Li++', graphposefi='GraphPose-Fi', dtpose='DT-Pose', xfi='X-Fi')
RECIPES = {
    'metafipp': (Stage('pose',30,32,32,.001,'momentum','mse',frames=64,precision='float16',schedule='linear'),),
    'hpeli': (Stage('pose',30,32,32,.001,'adam','mse'),),
    'graphposefi': (Stage('pose',30,256,32,.0003,'adamw_graph','mpjpe',frames=296,precision='bfloat16',schedule='cosine5',decay=.02),),
    'dtpose': (Stage('pretrain',100,4096,256,.0024,'adamw_mae','pair',frames=296,schedule='cosine10',decay=.05),
               Stage('pose',50,32,32,.001,'sgd','mpjpe',decay=.01)),
    'xfi': (Stage('pretrain',100,16,16,.001,'adamw','mse',interval=10,steps=1000),
            Stage('pose',100,16,16,.001,'adamw','mse',interval=10,steps=1000)),
}


def build(model, stage, previous):
    root = guard_path(BENCH / REPO[model] / 'my_work')
    sys.path.insert(0, str(root))
    if model == 'metafipp':
        m = importlib.import_module('models.mynetwork')
        net = m.posenet(); net.apply(m.weights_init)
        return net, lambda x: net(x[:,None])[0]
    if model == 'hpeli':
        from hpe_models import DSKNetTransMMFI
        net = DSKNetTransMMFI()
        return net, lambda x: net(x[:,None])[0]
    if model == 'graphposefi':
        from model.model import GraphPoseFiNet
        net = GraphPoseFiNet(num_keypoints=17,num_coor=3,pretrained_weights=False)
        return net, lambda x: net(x.unsqueeze(-1))[0]
    if model == 'xfi':
        from models.mynetwork import posenet
        if stage.name == 'pretrain':
            net = posenet()
        else:
            from xfi_csi import XFiCSI
            net = XFiCSI(previous.cpu())
        return net, net
    if model == 'dtpose':
        sys.path.insert(0,str(guard_path(root/'.deps')))
        from dtpose_model import MAE_Encoder, MAE_ViT, ViT_Pose_Decoder
        if stage.name == 'pretrain':
            net = MAE_ViT(encoder_layer=4,decoder_layer=2,mask_ratio=.8)
            return net, lambda x: net(x,'train')
        net = ViT_Pose_Decoder(MAE_Encoder(num_layer=4))
        enc = previous.encoder.state_dict()
        frozen = {k:enc[k] for k,p in net.named_parameters() if not p.requires_grad}
        net.load_state_dict(frozen,strict=False)
        return net, lambda x: net(x)[0]
    raise ValueError(model)


def optimizer(net, stage):
    params = [p for p in net.parameters() if p.requires_grad]
    o = torch.optim
    if stage.optim in ('momentum','sgd'):
        return o.SGD(params,lr=stage.lr,momentum=.9 if stage.optim=='momentum' else 0.,weight_decay=stage.decay)
    if stage.optim == 'adam': return o.Adam(params,lr=stage.lr)
    if stage.optim == 'adamw_graph':
        from utils import param_groups_simple
        return o.AdamW(param_groups_simple(net,lr=stage.lr,wd=stage.decay),lr=stage.lr,weight_decay=0.)
    if stage.optim == 'adamw_mae':
        return o.AdamW(params,lr=stage.lr,betas=(.9,.95),weight_decay=stage.decay)
    return o.AdamW(params,lr=stage.lr)


def lr_factor(stage, epoch, total):
    if stage.schedule == 'linear': return 1.-epoch/total
    if stage.schedule.startswith('cosine'):
        warm = int(stage.schedule[6:])
        if epoch < warm: return (epoch+1)/warm
        return .5*(1+math.cos(math.pi*(epoch-warm)/max(1,total-warm)))
    return 1.


def training_frames(stage):
    if stage.frames==64:
        edges = np.linspace(0,297,65,dtype=int)
        return (edges[:-1]+edges[1:])//2
    return range(stage.frames)
