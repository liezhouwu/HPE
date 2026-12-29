"""Guarded, frame-local MMFi CSI preprocessing (no historical cache imports)."""
from collections import OrderedDict
from pathlib import Path
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.io import loadmat
import torch
from torch.utils.data import Dataset, Sampler
from loro_splits import HERE, KEYS, data_path, guard_path, read_pose

SHAPE = (297, 3, 114, 10)


def normalize_frames(frames):
    frames = np.array(frames, dtype=np.float32, copy=True)
    valid = np.isfinite(frames)
    axes = (1,2)
    total = np.where(valid,frames,0.).sum(axes, keepdims=True)
    count = valid.sum(axes, keepdims=True)
    mean = np.divide(total,count,out=np.zeros_like(total),where=count>0)
    frames = np.where(valid,frames,mean)
    low = frames.min((1,2,3),keepdims=True)
    scale = frames.max((1,2,3),keepdims=True)-low
    return np.divide(frames-low,scale,out=np.zeros_like(frames),where=scale>0)


class FrameStore:
    def __init__(self, root):
        self.root = guard_path(root).resolve()
        self.directory = guard_path(HERE / 'wifi_frame_v1')
        self.maps = OrderedDict()

    def path(self, row):
        r,s,a = KEYS[row]
        return guard_path(self.directory / r / s / (a+'.npy'))

    def prepare_one(self,row):
        dest = self.path(row)
        if dest.is_file():
            x = np.load(dest,mmap_mode='r',allow_pickle=False)
            if x.shape != SHAPE or x.dtype != np.float32:
                raise ValueError(f'Invalid frame pack: {dest}')
            return
        matrix = np.empty(SHAPE,np.float32)
        key = KEYS[row]
        folder = data_path(self.root,key,'wifi-csi')
        for i in range(SHAPE[0]):
            f = folder / f'frame{i+1:03d}.npy'
            if f.is_file():
                f = data_path(self.root,key,'wifi-csi',f.name)
                x = np.load(f,allow_pickle=False)
            else:
                f = data_path(self.root,key,'wifi-csi',f.with_suffix('.mat').name)
                x = loadmat(f,variable_names=['CSIamp'])['CSIamp']
            if x.shape != SHAPE[1:]:
                raise ValueError(f'Invalid CSI frame shape: {f}: {x.shape}')
            matrix[i] = x
        matrix = normalize_frames(matrix)
        dest.parent.mkdir(parents=True,exist_ok=True)
        tmp = dest.with_suffix('.tmp')
        with tmp.open('wb') as f:
            np.save(f,matrix,allow_pickle=False)
        tmp.replace(dest)

    def prepare(self, rows, label, temporary=False):
        print(f'Preparing {label}: {len(rows)} named WiFi recordings',flush=True)
        t = time.perf_counter()
        with ThreadPoolExecutor(max_workers=4) as pool:
            for i,_ in enumerate(pool.map(self.prepare_one,rows),1):
                if i % 100 == 0: print(f'  {label} {i}/{len(rows)}',flush=True)
        print(f'Prepared {label} in {time.perf_counter()-t:.1f}s',flush=True)

    def frame(self,row,frame):
        try:
            x = self.maps.pop(row)
        except KeyError:
            r,s,a = KEYS[row]
            # Directory was checked when the pack was prepared.
            x = np.load(self.directory / r / s / (a+'.npy'),mmap_mode='r',allow_pickle=False)
        self.maps[row] = x
        if len(self.maps) > 600:
            self.maps.popitem(last=False)
        return np.array(x[frame],copy=True)


class Frames(Dataset):
    def __init__(self,store,rows,frames,kind):
        self.store,self.rows,self.frames,self.kind = store,tuple(rows),tuple(frames),kind
        if len(set(self.rows)) != len(self.rows) or any(not 0 <= r < len(KEYS) for r in self.rows):
            raise ValueError('Invalid recording indices')
        self.poses = [read_pose(store.root,KEYS[r]) for r in self.rows] if kind=='label' else None

    def __len__(self):
        return len(self.rows)*len(self.frames)

    def __getitem__(self,index):
        j,f = divmod(index,len(self.frames)); row,frame = self.rows[j],self.frames[f]
        x = self.store.frame(row,frame)
        if self.kind == 'label': return x,self.poses[j][frame]
        if self.kind == 'pair': return x,self.store.frame(row,frame+1)
        return x


class ClipBatches(Sampler):
    def __init__(self,ds,size,seed):
        self.ds,self.size,self.seed = ds,size,seed

    def __len__(self):
        return len(self.ds.rows)*((len(self.ds.frames)+self.size-1)//self.size)

    def __iter__(self):
        rng = np.random.default_rng(self.seed)
        n = len(self.ds.frames)
        for j in rng.permutation(len(self.ds.rows)):
            idx = j*n+rng.permutation(n)
            for i in range(0,n,self.size):
                yield idx[i:i+self.size].tolist()
