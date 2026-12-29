"""Zero-label adaptation primitives. Target labels only construct the stress subsets."""
import numpy as np
from scipy.special import logsumexp, softmax

POOLS = ('LOSO','Full-Room')
METHODS = ('A1','A2','B')
RIDGE_ALPHAS = (.1,1.,10.,100.,1000.)


def query_pools(subjects, protocol):
    rows = np.arange(len(subjects))
    if protocol == 'Full-Room':
        yield rows,rows
    elif protocol == 'LOSO':
        for subject in np.unique(subjects):
            query = subjects==subject
            yield rows[query],rows[~query]
    else:
        raise ValueError(protocol)


def column_offsets(logits, steps=20):
    """Freeze column multipliers, then independently normalize each query row."""
    if not len(logits):
        raise ValueError('Empty alignment pool')
    offset = np.zeros(logits.shape[1])
    for _ in range(steps):
        shifted = logits+offset
        log_prob = shifted-logsumexp(shifted,axis=1,keepdims=True)
        offset += np.log(len(logits)/logits.shape[1])-logsumexp(log_prob,axis=0)
    return offset


def apply_stats(query, pool, method, source_std=None):
    if method == 'B':
        return query+column_offsets(pool)
    centered = query-pool.mean(0)
    if method == 'A1':
        return centered
    if method == 'A2':
        return centered/(pool.std(0)+1e-6)*source_std
    raise ValueError(method)


def align(z, subjects, protocol, method, source_std=None):
    result = np.empty(z.shape,dtype=np.float64)
    for query, pool in query_pools(subjects,protocol):
        result[query] = apply_stats(z[query],z[pool],method,source_std)
    return result


def stress_indices(labels, seed, fold):
    rng = np.random.default_rng(np.random.SeedSequence([seed,fold]))
    reduced = np.sort(rng.choice(27,14,replace=False))
    all_rows = []
    for action in range(27):
        rows = np.flatnonzero(labels==action)
        if action in reduced:
            rows = rng.choice(rows,round(.3*len(rows)),replace=False)
        all_rows.extend(rows.tolist())
    return np.asarray(sorted(all_rows)),reduced


def standardize(query,pool):
    return (query-pool.mean(0))/np.maximum(pool.std(0),1e-6)


def target_features(x,subjects,protocol):
    norm = np.empty_like(x)
    for query,pool in query_pools(subjects,protocol):
        norm[query] = standardize(x[query],x[pool])
    return norm


def ridge(x,labels,alpha):
    return np.linalg.solve(x.T@x+alpha*np.eye(x.shape[1]),x.T@np.eye(27)[labels])


def contrast_rms(z):
    return float(np.sqrt(np.mean((z-z.mean(1,keepdims=True))**2)))


def fit_c(x,labels,rooms,subjects,historical_tf):
    """Source rooms alone determine alpha and the historical TF logit scale."""
    normalized = np.empty_like(x)
    for room in np.unique(rooms):
        mask = rooms==room
        normalized[mask] = standardize(x[mask],x[mask])
    query_features = {}
    for protocol in POOLS:
        query_features[protocol] = np.empty_like(x)
        for room in np.unique(rooms):
            mask = rooms==room
            query_features[protocol][mask] = target_features(x[mask],subjects[mask],protocol)
    trials = {}
    for alpha in RIDGE_ALPHAS:
        oof = {p:np.empty((len(x),27)) for p in POOLS}
        for room in np.unique(rooms):
            test = rooms==room
            w = ridge(normalized[~test],labels[~test],alpha)
            for protocol in POOLS:
                oof[protocol][test] = query_features[protocol][test]@w
        trials[alpha] = oof
    accuracy = {alpha:float((oof['LOSO'].argmax(1)==labels).mean()) for alpha,oof in trials.items()}
    alpha = max(RIDGE_ALPHAS,key=lambda a:(accuracy[a],a))
    raw_oof = trials[alpha]
    factor = contrast_rms(historical_tf)/max(contrast_rms(raw_oof['LOSO']),1e-12)
    return dict(alpha=alpha,scale=factor,source_alpha_top1=accuracy,
                weight=ridge(normalized,labels,alpha)*factor,
                inner={p:z*factor for p,z in raw_oof.items()})
