"""One isolated CPU complexity worker. Synthetic inputs; model-forward scope."""
import json
import sys
from time import perf_counter
import numpy as np
import torch
from torch import nn
from common import *

REPOS=dict(metafipp='MetaFi++',hpeli='HPE-Li++',graphposefi='GraphPose-Fi',dtpose='DT-Pose',xfi='X-Fi')
NAMES=(*MODELS,'v1','geo_proto_e2e_x3','geo_proto_e2e_x1')


def build(name):
    aux=False
    if name in REPOS:
        root=guard(BENCH/REPOS[name]/'my_work'); sys.path.insert(0,str(root))
        if name=='metafipp':
            from models.mynetwork import posenet
            net=posenet(); forward=lambda x:net(x[:,None])[0]
        elif name=='hpeli':
            from hpe_models import DSKNetTransMMFI
            net=DSKNetTransMMFI(); forward=lambda x:net(x[:,None])[0]
        elif name=='graphposefi':
            from model.model import GraphPoseFiNet
            net=GraphPoseFiNet(num_keypoints=17,num_coor=3,pretrained_weights=False); forward=lambda x:net(x.unsqueeze(-1))[0]
        elif name=='dtpose':
            sys.path.insert(0,str(guard(root/'.deps')))
            from dtpose_model import MAE_Encoder,ViT_Pose_Decoder
            net=ViT_Pose_Decoder(MAE_Encoder(num_layer=4)); forward=lambda x:net(x)[0]
        else:
            from models.mynetwork import posenet
            from xfi_csi import XFiCSI
            net=XFiCSI(posenet()); forward=net
        return net,forward,torch.randn(50,3,114,10),False
    if name=='v1':
        def spec():
            def block(a,b,pool): return nn.Sequential(nn.Conv2d(a,b,3,padding=1,bias=False),nn.BatchNorm2d(b),nn.GELU(),pool)
            return nn.Sequential(block(5,24,nn.MaxPool2d(2)),block(24,48,nn.MaxPool2d(2)),block(48,64,nn.AdaptiveAvgPool2d(1)),nn.Flatten(),nn.Dropout(.2),nn.Linear(64,27))
        factory=spec; count=3
    else:
        import importlib.util
        s=importlib.util.spec_from_file_location('p1_backbone',guard(C1/'models.py')); m=importlib.util.module_from_spec(s); s.loader.exec_module(m)
        factory=lambda:m.make_model('freqtime_mix',.2); count=3 if name.endswith('x3') else 1
    net=nn.ModuleList([factory() for _ in range(count)])
    # TF105 logistic inference includes a [27,105] weight and bias, not its feature extractor.
    net.append(nn.Linear(105,27)); tx=torch.randn(1,105)
    def forward(x): return (torch.stack([model(x) for model in net[:-1]]).mean(0)+net[-1](tx))*.5
    return net,forward,torch.randn(1,5,24,50),True


def count_ops(net, forward, sample, repeat):
    # Graph pose may expose parameter views with requires_grad in inference mode;
    # no_grad is sufficient for the profiler and avoids that autograd-hook mismatch.
    with torch.no_grad():
        try:
            from torch.utils.flop_counter import FlopCounterMode
            with FlopCounterMode(display=False) as flop:
                forward(sample)
            count=int(flop.get_total_flops())*repeat
            return dict(flops_per_clip_counted=count,macs_per_clip_2flop_equivalent=count/2,
                        profiler='torch.utils.flop_counter.FlopCounterMode (counted ops only; unsupported ops excluded)')
        except Exception as e:
            err=f'{type(e).__name__}: {e}'
            try:
                from thop import profile
                class Adapter(nn.Module):
                    def __init__(self):
                        super().__init__(); self.net=net
                    def forward(self,x): return forward(x)
                ops,_=profile(Adapter().eval(),inputs=(sample,),verbose=False)
                ops=float(ops)*repeat
                return dict(flops_per_clip_counted=2*ops,macs_per_clip_2flop_equivalent=ops,
                            profiler='THOP (reported ops as MAC-equivalent; FLOPs=2×ops, supported modules only)',primary_profiler_error=err)
            except Exception as fallback:
                return dict(profiler_error=err,fallback_profiler_error=f'{type(fallback).__name__}: {fallback}')


def main(name,flops_only=False,latency_retry=False):
    assert name in NAMES
    torch.manual_seed(42); torch.set_num_threads(1)
    net,f,x,router=build(name); net.eval()
    shape=([list(x.shape),[1,105]] if router else [[1,3,114,10]])
    scope=('One spectrum + pre-extracted TF105 vector; excludes CSI feature extraction and geometric routing' if router else 'One 50-frame clip, each frame forwarded at batch=1; excludes CSI I/O and preprocessing')
    out=dict(model=name,cpu_threads=1,input_shapes=shape,scope=scope,total_params=sum(p.numel() for p in net.parameters()),
             trainable_params=sum(p.numel() for p in net.parameters() if p.requires_grad))
    file=f'cost_{name}{"_ops_retry" if flops_only else "_latency_retry" if latency_retry else ""}.json'; dump(file,out)
    sample=x if router else x[:1]
    with torch.inference_mode():
        assert f(sample).shape==((1,27) if router else (1,17,3))
    out.update(count_ops(net,f,sample,1 if router else 50)); dump(file,out)
    if flops_only: return
    with torch.inference_mode():
        if router:
            call=lambda:f(x)
        else:
            def call(): return torch.cat([f(frame) for frame in x.split(1)])
        for i in range(20):
            call()
            if latency_retry and (i+1)%5==0:
                out['latency_progress']=dict(warmup=i+1,timed=0); dump(file,out)
        times=[]
        for i in range(100):
            start=perf_counter(); call(); times.append((perf_counter()-start)*1000)
            if latency_retry and (i+1)%10==0:
                out['latency_progress']=dict(warmup=20,timed=i+1); dump(file,out)
        out['cpu_latency']=dict(median_ms=float(np.median(times)),p95_ms=float(np.quantile(times,.95)),warmup=20,timed=100)
        dump(file,out); print(name,'CPU ms:',out['cpu_latency']['median_ms'],flush=True)

if __name__=='__main__': main(sys.argv[1],sys.argv[2:]==['--flops-only'],sys.argv[2:]==['--latency-retry'])

