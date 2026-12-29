"""Feature projection, label-access boundaries, and closed-form CKM fits."""
import numpy as np
import torch

from algebra import gpr, graph_penalty, nystrom, reverse_warp, ridge, standardize, stratified, whitener

MODELS = ('Ridge','GPR_Gated','SPDAlign','EA_Ridge','EA_GPR','Laplacian','Anchor_Debias')
TIER1 = MODELS[:3]
TIER2 = MODELS[3:]
HEADS = ('A_only','B1','B2','B1+B2')


class FeatureStore:
    def __init__(self, blocks, device):
        self.blocks = [torch.as_tensor(a,device=device).reshape(30,27,50,a.shape[-1]) for a in blocks]

    def view(self, source_ids, feature):
        pieces = range(4) if feature == 'F5' else (int(feature[-1])-1,)
        mapping = []
        for k in pieces:
            def double(x):
                return torch.cat((x,x.mean(dim=-2,keepdim=True).expand_as(x)),dim=-1)
            if feature == 'F5':
                ref = double(self.blocks[k][source_ids]).flatten(0,2)
                # Use the full source recordings with a fixed 5-frame stride for this preprocessing PCA.
                ref = ref[::5]
                norm = standardize(ref)
                x = norm(ref)
                _, v = torch.linalg.eigh(x.T @ x)
                direction = v[:,-64:].contiguous()
                scale = (x @ direction).square().sum(-1).mean().sqrt().clamp_min(1.e-6)
                mapping.append((k,norm,direction,scale))
            else:
                mapping.append((k,None,None,None))
        def get(subject_ids):
            output = []
            for k,norm,direction,scale in mapping:
                x = double(self.blocks[k][subject_ids])
                output.append(x if norm is None else (norm(x) @ direction)/scale)
            return torch.cat(output,dim=-1)
        return get


class Unlabeled:
    """A pool carries only features. Its access list is checked at each construction."""
    def __init__(self, get, ids, anchor_ids=(), forbidden=(), cap=512):
        if set(ids)&set(forbidden) or len(set(ids))!=len(ids) or not len(ids):
            raise ValueError('Invalid unlabeled pool membership')
        self.ids = tuple(ids)
        self.anchor_ids = tuple(anchor_ids)
        self.cap = cap
        self.tensor = get(list(ids))
        self.flat = self.tensor.flatten(0,2)
        self.mu, self.white, _ = whitener(self.flat)
        self.centered = (self.tensor-self.mu) @ self.white
        self.graphs = {}

    def transform(self,x):
        return (x-self.mu) @ self.white

    def graph(self, scale):
        if scale not in self.graphs:
            centers = stratified(self.centered,self.cap)
            phi = nystrom(centers,scale*self.flat.shape[-1])
            all_features = self.centered.flatten(0,2)
            graph = graph_penalty(all_features,phi(all_features))
            self.graphs[scale] = (phi,graph)
        return self.graphs[scale]


def rank_logits(support, query):
    # 27 known calibration actions yield nearest class prototypes in CSI space.
    mu = support.mean(1)
    q = query.mean(dim=-2)
    lengths = (mu-mu.mean(0)).square().sum(-1).mean().clamp_min(1.e-6)
    return -(q[...,None,:]-mu).square().sum(-1)/lengths


def rel_target(view, index, pca, offset, b2, order, fit_frames):
    gt = view.gt[index][order][:,fit_frames]
    root = gt[...,0,:]-view.root[index][order][:,fit_frames]-offset
    y_rel = gt-gt[...,:1,:]
    p1 = ((y_rel-view.rel[index][order][:,None]).flatten(-2) @ pca)
    p2 = ((y_rel-b2[order][:,None]).flatten(-2) @ pca)
    return torch.cat((root,p1,p2),dim=-1).flatten(0,1)


class Episode:
    def __init__(self, get, view, support, pca, offsets, b2_weight, model, pool=None, source=None,
                 order=None, fit_frames=slice(None)):
        if pool is None and model in TIER2 or pool is not None and model in TIER1:
            raise ValueError('Incorrect unlabeled population for tier')
        self.get, self.view, self.support = get, view, support
        self.pca, self.offset, self.model = pca, offsets[support],model
        self.pool, self.b2_weight = pool,b2_weight
        self.order = slice(None) if order is None else order
        self.fit_frames = fit_frames
        one = get(int(view.ids[support]))
        self.transform = standardize(one.flatten(0,1)) if pool is None else pool.transform
        self.local_shape = one.shape
        self.x_full = self.transform(one)
        self.action_support = self.x_full if order is None else self.x_full[np.argsort(order)]
        b2 = self.route(view.logits[support],self.x_full)
        self.y = rel_target(view,support,pca,self.offset,b2,self.order,fit_frames)
        self.source = source
        self.x = self.x_full[:,fit_frames].flatten(0,1)

    def route(self,historical,query,view=None):
        view = self.view if view is None else view
        if self.b2_weight == 0:
            return None if historical is None else view.relative(historical)
        scores = rank_logits(self.action_support,query)
        return view.relative((1-self.b2_weight)*historical+self.b2_weight*scores)

    def fit(self, cfg):
        x,y = self.x,self.y
        alpha, ls, noise, beta, mix, gamma = [cfg[k] for k in ('alpha','length','noise','beta','mix','gamma')]
        if self.model=='SPDAlign' and mix>0:
            src_raw, src_y = self.source
            mapped = self.transform(reverse_warp(src_raw,self.get(int(self.view.ids[self.support])))).flatten(0,2)
            w = torch.cat((x.new_full((len(x),),1-mix),x.new_full((len(mapped),),mix*len(x)/len(mapped))))
            model = ridge(torch.cat((x,mapped)),torch.cat((y,src_y)),alpha,weights=w)
        elif self.model in ('GPR_Gated','EA_GPR'):
            predictor = gpr(x,y,ls*x.shape[-1],noise)
            model = lambda a:predictor(a,beta)
        elif self.model=='Laplacian':
            phi, gram = self.pool.graph(ls)
            regressor = ridge(phi(x),y,alpha,gamma*gram)
            model = lambda a:regressor(phi(a))
        else:
            model = ridge(x,y,alpha)
        debias = 0.
        if self.model=='Anchor_Debias':
            debias = (model(torch.zeros_like(x[:1]))-model(x.mean(0,keepdim=True)))[...,:3]
        def predict(view,index,selection=slice(None),permutation=None):
            ids = np.atleast_1d(index)
            if view is self.view and self.support in ids:
                raise ValueError('Support subject entered query')
            requested = np.isscalar(index)
            subjects = int(view.ids[index]) if requested else list(view.ids[index])
            q = self.transform(self.get(subjects))
            if permutation is not None:
                if not requested:
                    raise ValueError('Frame control requires one query subject')
                ordering = torch.arange(q.shape[0],device=q.device)[:,None]
                q = q[ordering,permutation]
            frames = q[...,selection,:]
            pred = model(frames.reshape(-1,frames.shape[-1])).reshape(*frames.shape[:-1],-1)
            base_rel = view.rel[index]
            routed = base_rel if self.b2_weight == 0 else self.route(view.logits[index],q,view)
            root = view.root[index][...,selection,:]+self.offset+pred[...,:3]-debias
            b1 = (pred[...,3:19] @ self.pca.T).reshape(*pred.shape[:-1],17,3)
            both = (pred[...,19:] @ self.pca.T).reshape(*pred.shape[:-1],17,3)
            b1[...,0,:] = both[...,0,:] = 0.
            return root, (base_rel.unsqueeze(-3).expand_as(b1),base_rel.unsqueeze(-3)+b1,
                          routed.unsqueeze(-3).expand_as(b1),routed.unsqueeze(-3)+both)
        return predict


def source_supervision(get, source, pca):
    x = torch.cat([get(list(a.ids)) for a in source])
    y = []
    for view in source:
        shift = (view.gt[...,0,:]-view.root).mean((1,2),keepdim=True)
        root = view.gt[...,0,:]-view.root-shift
        r = view.gt-view.gt[...,:1,:]-view.rel[:,:,None]
        rel = r.flatten(-2) @ pca
        y.append(torch.cat((root,rel,rel),dim=-1).flatten(0,2))
    return x,torch.cat(y)
