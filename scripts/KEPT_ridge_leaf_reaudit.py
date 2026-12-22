#!/usr/bin/env python3
"""Read-only KEPT leaf-only ridge audit for the six outstanding SOP/Birds pairs.

Uses existing corpus.json and induced_seed{0,1,2}.npz, never cached survival
scores. Checks the full ordered subset, aligned taxonomy leaf partition,
shared leaf resolution for reference/before/after at every seed, and known
graph metadata. Does NOT claim to validate coarse-level partitions or
historical embedding provenance. Output is a new comparison table, not a
replacement for the main paper's primary CSV. Requires NumPy and the
previously supplied KEPT_validate_upstream_v2.py in the same directory.
"""
import argparse, csv, hashlib, json
from pathlib import Path
from collections import defaultdict
import numpy as np
from KEPT_validate_upstream_v2 import summary

DFN = 'openclip_vitl14_dfn2b'
DC = 'openclip_vitl14_datacomp'
PAIRS = [
    ('sop', DFN, 'mobileclip2_b', .5, 2),
    ('sop', DC, 'mobileclip_b', .5, 2),
    ('sop', DFN, 'mobileclip2_l14', .5, 2),
    ('inat2021_birds', DFN, 'mobileclip2_b', .3, 7),
    ('inat2021_birds', DFN, 'mobileclip2_s0', .3, 7),
    ('inat2021_birds', DFN, 'mobileclip2_l14', .3, 7),
]

def metadata(path):
    p = path/'meta.json'
    return json.loads(p.read_text()) if p.exists() else {}

def leaf(run, name, seed, n_items, n_levels):
    md = metadata(run/name)
    for field, expected in [('k',8),('algo','leiden'),('coarse','leiden')]:
        if field in md and md[field] != expected:
            raise ValueError(f'{name}: {field}={md[field]!r}, expected {expected!r}')
    if md.get('match') not in (None, 'teacher'):
        raise ValueError(f'{name}: match={md["match"]!r}, expected teacher')
    p=run/name/f'induced_seed{seed}.npz'
    with np.load(p,allow_pickle=False) as z:
        ix=z['subset'].copy()
        parts=z['partitions'].copy()
        res=z['resolutions'].copy()
    # Original 04_survival uses gl-1 when len(parts)==len(level_names)-1.
    # Reject other shapes rather than assume the last partition is the leaf.
    if parts.shape!=(n_levels-1,len(ix)) or res.shape!=(n_levels-1,):
        raise ValueError(f'{p}: unexpected aligned partition/resolution shape')
    if ix.ndim!=1 or not np.issubdtype(ix.dtype,np.integer):
        raise ValueError(f'{p}: invalid subset dtype/shape')
    if len(ix)!=n_items or np.any(ix<0) or np.any(ix>=n_items) or len(np.unique(ix))!=len(ix):
        raise ValueError(f'{p}: expected complete unique corpus subset')
    if not np.isfinite(res[-1]):
        raise ValueError(f'{p}: no finite leaf resolution')
    a=parts[-1]
    if not np.issubdtype(a.dtype,np.integer) or np.any(a<0):
        raise ValueError(f'{p}: invalid cluster labels')
    # Hash the actual aligned subset and leaf partition, not metadata alone.
    h=hashlib.sha256()
    for x in (ix,a,np.array([res[-1]],dtype='<f8')):
        h.update(np.asarray(x,dtype='<f8' if x.dtype.kind=='f' else '<i8').tobytes())
    return ix,a,float(res[-1]),h.hexdigest(),int(len(np.unique(a)))

def scores(a,groups):
    _,p=np.unique(a,return_inverse=True)
    size=np.bincount(p)
    # Only intersecting clusters need consideration: all other IoUs are zero.
    q=[]
    for ids in groups:
        ids=np.asarray(ids,dtype=np.int64)
        c,n=np.unique(p[ids],return_counts=True)
        q.append(float(np.max(n/(len(ids)+size[c]-n))))
    return np.array(q)

def paired_delta(T,B,A,rng,draws):
    vals=[]
    for _ in range(draws):
        ix=rng.integers(0,len(T),len(T))
        t,b,a=T[ix],B[ix],A[ix]
        n=t.sum(axis=0)
        if np.any(n==0):continue
        ceiling=np.mean([(t[:,i]&t[:,j]).sum()/n[i] for i in range(3) for j in range(3) if i!=j])
        if ceiling>0:
            vals.append((np.mean((t&a).sum(axis=0)/n)-np.mean((t&b).sum(axis=0)/n))/ceiling)
    return (float(np.percentile(vals,2.5)),float(np.percentile(vals,97.5)),len(vals)) if vals else (None,None,0)

def audit(runs,dataset,teacher,before,tau,level,draws):
    run=runs/dataset; after=before+'_lin'
    raw=(run/'corpus.json').read_bytes()
    corpus=json.loads(raw); items=corpus['items']; n_levels=len(corpus['level_names'])
    if n_levels != level+1: raise ValueError(f'{dataset}: unexpected taxonomy depth {n_levels}')
    names=[teacher,before,after]; loaded={name:[] for name in names}
    row=dict(dataset=dataset,reference=teacher,student=before,mapped_student=after,level=level,tau=tau,
             match='best',scope='leaf_only_from_partitions',corpus_sha256=hashlib.sha256(raw).hexdigest())
    for name in names:
        for seed in range(3):
            loaded[name].append(leaf(run,name,seed,len(items),n_levels))
    for role,name in zip(('reference','before','after'),names):
        row[role+'_leaf_resolutions']=';'.join(str(x[2]) for x in loaded[name])
        row[role+'_leaf_clusters']=';'.join(str(x[4]) for x in loaded[name])
        row[role+'_leaf_hashes']=';'.join(x[3] for x in loaded[name])
        if len(set(x[2] for x in loaded[name]))!=1:
            row['status']='HOLD';row['reason']=role+' leaf resolution changes across seeds';return row
    ix=loaded[teacher][0][0]
    if any(not np.array_equal(x[0],ix) for vals in loaded.values() for x in vals):
        row['status']='HOLD';row['reason']='ordered subset differs between models/seeds';return row
    if len({x[2] for vals in loaded.values() for x in vals})!=1:
        row['status']='HOLD';row['reason']='reference/before/after leaf resolutions differ';return row
    groups=defaultdict(list)
    for i,j in enumerate(ix):
        path=tuple(items[int(j)]['path'][:level+1])
        groups[path].append(i)
    groups=[groups[k] for k in sorted(groups) if len(groups[k])>=5]
    if len(groups)<2: raise ValueError('Fewer than two eligible concepts')
    T,B,A=[np.stack([scores(x[1],groups)>=tau for x in loaded[n]],axis=1) for n in names]
    b=summary(T,B,np.random.default_rng(0),draws)
    a=summary(T,A,np.random.default_rng(0),draws)
    if not np.isfinite(b['ncr_ordered']) or not np.isfinite(a['ncr_ordered']):
        raise ValueError('NCR undefined')
    lo,hi,nd=paired_delta(T,B,A,np.random.default_rng(0),draws)
    row.update(status='PASS_LEAF',reason='same reference, ordered subset and leaf resolution; recomputed both sides',
               n_concepts=len(T),reference_resolved_counts=b['reference_resolved_counts'],
               cc_reference=b['cc_reference'],baseline_ordered=b['baseline_ordered'],
               crr_before=b['crr_macro'],crr_after=a['crr_macro'],
               ncr_before=b['ncr_ordered'],ncr_after=a['ncr_ordered'],
               ncr_delta_pp=100*(a['ncr_ordered']-b['ncr_ordered']),
               delta_ci_lo_pp=None if lo is None else 100*lo,
               delta_ci_hi_pp=None if hi is None else 100*hi,valid_bootstrap_draws=nd)
    return row

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs',type=Path,default=Path('runs'))
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--bootstrap',type=int,default=1000)
    args=p.parse_args()
    rows=[]
    for pair in PAIRS:
        try: row=audit(args.runs,*pair,args.bootstrap)
        except Exception as e:
            dataset,teacher,before,tau,level=pair
            row=dict(dataset=dataset,reference=teacher,student=before,mapped_student=before+'_lin',level=level,tau=tau,scope='leaf_only_from_partitions',status='HOLD',reason=f'{type(e).__name__}: {e}')
        rows.append(row)
        print(row['dataset'],row['student'],row['status'],row['reason'])
    args.out.parent.mkdir(parents=True,exist_ok=True)
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with args.out.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    print(f'Wrote {len(rows)} comparison rows to {args.out}; {sum(r["status"]=="PASS_LEAF" for r in rows)} passed leaf-only checks.')
if __name__=='__main__':main()
