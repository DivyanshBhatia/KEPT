#!/usr/bin/env python3
"""Read-only audit of KEPT's saved concept records / optional partitions.

Requires numpy. No GPU, images, checkpoints or graph libraries required.
Example (from the KEPT root):
  python KEPT_validate_upstream.py --runs runs --out report/upstream_validation.csv --check-partitions
Or use existing seed-level exports:
  python KEPT_validate_upstream.py --exports report/export_t2i_*.csv --out report/seed_validation.csv
Input files are never modified. Output contains one row per pair/level/setting.
Bootstrap resamples concept IDs jointly across seeds; conditional on saved partitions.
"""
import argparse, csv, itertools, json, math
from collections import defaultdict
from pathlib import Path
import numpy as np


def summary(T, S, rng, draws=1000):
    # T,S: aligned concept x seed boolean matrices
    t=T.sum(axis=0); s=S.sum(axis=0); both=(T&S).sum(axis=0)
    if np.any(t==0):
        raise ValueError('At least one reference seed resolves no concepts; CRR/NCR undefined.')
    m=T.shape[1]
    if m<2: raise ValueError('At least two clustering seeds required.')
    pairs=list(itertools.combinations(range(m),2))
    cross=np.stack([(T[:,i]&T[:,j]).astype(np.int32) for i,j in pairs],axis=1)
    o=cross.sum(axis=0)
    i=np.array([a for a,b in pairs]); j=np.array([b for a,b in pairs])
    fwd=float(np.mean(o/t[i])); ordered=float(np.mean(np.r_[o/t[i],o/t[j]]))
    macro=float(np.mean(both/t)); pooled=float(both.sum()/t.sum())
    rcr=float(np.mean(both/s)) if np.all(s>0) else math.nan
    result=dict(n_concepts=len(T),n_seeds=m,reference_resolved_counts=';'.join(map(str,t)),
                cc_reference=float(T.mean()),cc_student=float(S.mean()),crr_macro=macro,crr_pooled=pooled,
                baseline_forward=fwd,baseline_ordered=ordered,ncr_legacy=pooled/fwd if fwd else math.nan,
                ncr_ordered=macro/ordered if ordered else math.nan,rcr_macro=rcr,
                student_only=float((S&~T).mean()))
    result['ncr_change']=result['ncr_ordered']-result['ncr_legacy']
    # Preserve each concept's full seed vector in a bootstrap draw.
    samples=[]; raw=[]
    for _ in range(draws):
        ix=rng.integers(0,len(T),len(T))
        bt=T[ix].sum(axis=0)
        if np.any(bt==0): continue
        bo=cross[ix].sum(axis=0); bb=float(np.mean(np.r_[bo/bt[i],bo/bt[j]]))
        cr=float(np.mean((T[ix]&S[ix]).sum(axis=0)/bt))
        raw.append(cr)
        if bb>0: samples.append(cr/bb)
    def ci(x): return tuple(map(float,np.percentile(x,[2.5,97.5]))) if x else (math.nan,math.nan)
    result['crr_ci_lo'],result['crr_ci_hi']=ci(raw)
    result['ncr_ci_lo'],result['ncr_ci_hi']=ci(samples)
    result['valid_bootstrap_draws']=len(samples)
    return result


def labels_from_export(path):
    groups=defaultdict(dict)
    with open(path,newline='') as f:
        for r in csv.DictReader(f):
            if not r['reference_resolved'] or not r['student_resolved']: continue
            k=(r['dataset'],r['reference_checkpoint'],r['student_checkpoint'],int(r['level']))
            x=(r['concept_id'],int(r['seed']))
            if x in groups[k]: raise ValueError(f'{path}: duplicate {k} {x}')
            a,b=int(r['reference_resolved']),int(r['student_resolved'])
            if a not in (0,1) or b not in (0,1): raise ValueError(f'{path}: non-binary resolution')
            groups[k][x]=(a,b)
    for k,g in sorted(groups.items()):
        names=sorted({c for c,s in g}); seeds=sorted({s for c,s in g})
        if len(g)!=len(names)*len(seeds): raise ValueError(f'{path}: incomplete seed coverage for {k}')
        a=np.array([[g[c,s] for s in seeds] for c in names],bool)
        yield dict(source=str(path),dataset=k[0],reference=k[1],student=k[2],level=k[3],setting='seed_export',tau='',match='',partition_check='not requested'),a[:,:,0],a[:,:,1]


def verify_partitions(run, d, seeds, levels):
    """Recheck saved partitions independently, using the selected level in survival JSON.
    Recomputes best Jaccard and optional union matching for each concept.
    Checks row order, eligible concept labels, and per-seed reference/student subset identity.
    Does not rerun Leiden or regenerate embeddings.
    """
    corpus=json.loads((run/'corpus.json').read_text())
    items=corpus['items']; tau=float(d['tau']); match=d.get('match','best')
    reference_subset=None; seen_res={}
    for seed in seeds:
        pair=[]
        for role,name in [('teacher',d['teacher']),('student',d['student'])]:
            with np.load(run/name/f'induced_seed{seed}.npz') as z:
                subset=z['subset'].copy(); parts=z['partitions'].copy(); res=z['resolutions'].copy()
            if len(set(map(int,subset)))!=len(subset) or np.any(subset<0) or np.any(subset>=len(items)):
                raise ValueError(f'{run}/{name}/seed{seed}: invalid subset')
            if parts.ndim!=2 or parts.shape[1]!=len(subset): raise ValueError('Partition length mismatch')
            pair.append((subset,parts,res))
            if name in seen_res and not np.array_equal(seen_res[name],res,equal_nan=True):
                raise ValueError(f'{run}/{name}: resolution vector changes across seeds')
            seen_res[name]=res
            for lvl in levels:
                level=d['seeds'][seed][role]['levels'][lvl]
                p=parts[level['partition_level']]; _,p=np.unique(p,return_inverse=True)
                psize=np.bincount(p)
                groups=defaultdict(list)
                for i,x in enumerate(subset): groups[' > '.join(items[int(x)]['path'][:int(lvl)+1])].append(i)
                # For union, match script tie convention: first node encountered while scanning a cluster's members.
                owner={}; votes={}
                if match=='union':
                    by_item={i:k for k,ids in groups.items() for i in ids}
                    clusters=defaultdict(set)
                    for i,cid in enumerate(p): clusters[int(cid)].add(i)
                    for cid,ids in clusters.items():
                        v={}
                        for i in ids:
                            key=by_item[i]; v[key]=v.get(key,0)+1
                        owner[cid]=max(v,key=v.get)
                for key,r in level['nodes'].items():
                    ids=groups[key]
                    if len(ids)!=r['size']: raise ValueError(f'{name}: support mismatch {key}')
                    counts=np.bincount(p[ids],minlength=len(psize)); n=len(ids)
                    if match=='best':
                        q=float(np.max(counts/(n+psize-counts)))
                    else:
                        ix=[c for c,k in owner.items() if k==key]
                        inter=counts[ix].sum(); q=float(inter/max(1,n+psize[ix].sum()-inter))
                    if abs(q-float(r['jaccard']))>1e-8 or bool(r['survived'])!=(q>=tau):
                        raise ValueError(f'{run}/{name}/seed{seed}/level{lvl}: score mismatch {key} ({q} vs {r["jaccard"]})')
        if not np.array_equal(pair[0][0],pair[1][0]): raise ValueError(f'{run}/seed{seed}: teacher/student subset differs')
        if reference_subset is not None and not np.array_equal(reference_subset,pair[0][0]):
            raise ValueError(f'{run}: reference subset differs across seeds')
        reference_subset=pair[0][0]
        mp=run/d['student']/'meta.json'
        md=json.loads(mp.read_text()) if mp.exists() else {}
        if md.get('match')=='teacher' and not np.array_equal(pair[0][2],pair[1][2],equal_nan=True):
            raise ValueError(f'{run}: reference and student resolution vectors differ in shared-resolution run')
    return 'passed: subset, support, CRS, flags, seed resolution consistency; shared resolution checked when metadata specifies teacher matching'


def labels_from_run(path, check, manifest_entry=None):
    d=json.loads(path.read_text()); seeds=list(d['seeds']); run=path.parent
    if 'tau' not in d or d['tau'] is None:
        if manifest_entry is not None:
            if (d['teacher'],d['student']) != (manifest_entry['reference'],manifest_entry['student']):
                raise ValueError('Threshold manifest checkpoint mismatch')
            if 'match' in d and d['match'] != manifest_entry['match']:
                raise ValueError('Threshold manifest matching-mode mismatch')
            d['tau']=float(manifest_entry['tau'])
            d['match']=manifest_entry['match']

    levels=sorted(d['seeds'][seeds[0]]['teacher']['levels'],key=int)
    status='not requested'
    if check:
        try: status=verify_partitions(run,d,seeds,levels)
        except Exception as e: status=f'FAILED: {type(e).__name__}: {e}'
    for lvl in levels:
        names=sorted(d['seeds'][seeds[0]]['teacher']['levels'][lvl]['nodes'])
        a=[]; b=[]
        for seed in seeds:
            t=d['seeds'][seed]['teacher']['levels'][lvl]['nodes']; s=d['seeds'][seed]['student']['levels'][lvl]['nodes']
            if set(names)!=set(t) or set(names)!=set(s): raise ValueError(f'{path}: differing eligible concept population at {lvl}')
            if any(t[c]['size']!=s[c]['size'] for c in names): raise ValueError(f'{path}: concept size mismatch at {lvl}')
            a.append([bool(t[c]['survived']) for c in names]); b.append([bool(s[c]['survived']) for c in names])
        yield dict(source=str(path),dataset=run.name,reference=d['teacher'],student=d['student'],level=int(lvl),setting=path.stem,tau=d.get('tau',''),match=d.get('match','best'),partition_check=status),np.array(a).T,np.array(b).T


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--exports',nargs='+',type=Path,default=[])
    ap.add_argument('--runs',type=Path)
    ap.add_argument('--check-partitions',action='store_true')
    ap.add_argument('--bootstrap',type=int,default=1000)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--manifest',type=Path,help='Explicit run metadata from the receiling log; never guesses thresholds')
    ap.add_argument('--only-missing-tau',action='store_true',help='Check only survival JSONs without threshold metadata')
    args=ap.parse_args(); rows=[]; errors=[]
    manifest={}
    if args.manifest:
        with args.manifest.open(newline='') as f:
            for entry in csv.DictReader(f):
                key=Path(entry['source']).relative_to('runs').as_posix()
                if key in manifest: raise ValueError('Duplicate manifest key: '+key)
                manifest[key]=entry

    if not args.exports and not args.runs: ap.error('provide --exports or --runs')
    tasks=[(p,lambda p=p: labels_from_export(p)) for p in args.exports]
    if args.runs:
        for p in sorted(args.runs.rglob('survival_*.json')):
            rel=p.relative_to(args.runs)
            if rel.parts[0]=='runs': continue  # known nested mirror
            if args.only_missing_tau:
                try:
                    record=json.loads(p.read_text())
                    if record.get('tau') is not None: continue
                except Exception as e:
                    errors.append(f'{p}: {type(e).__name__}: {e}')
                    continue
            entry=manifest.get(rel.as_posix())
            tasks.append((p,lambda p=p,entry=entry: labels_from_run(p,args.check_partitions,entry)))
    for path,fn in tasks:
        try:
            for info,T,S in fn():
                try:
                    row={**info,**summary(T,S,np.random.default_rng(0),args.bootstrap)}
                    rows.append(row)
                    if info['partition_check'].startswith('FAILED'): errors.append(f'{path}: {info["partition_check"]}')
                except ValueError as e: errors.append(f'{path}, level {info["level"]}: {e}')
        except Exception as e: errors.append(f'{path}: {type(e).__name__}: {e}')
    if not rows: raise SystemExit('No valid rows. '+ '\n'.join(errors[:10]))
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    ep=args.out.with_suffix('.warnings.txt'); ep.write_text('\n'.join(dict.fromkeys(errors))+'\n' if errors else 'No warnings.\n')
    print(f'Wrote {len(rows)} rows to {args.out}; {len(set(errors))} warnings in {ep}')

if __name__=='__main__': main()
