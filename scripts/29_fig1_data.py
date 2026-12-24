#!/usr/bin/env python
"""Data behind Figure 1(a,b): leaf R@10 ratio (student / reference) against validated leaf NCR, one row per
reference-family pair on the hierarchical corpora, plus the calibration numbers quoted in Section 5.1.

    python scripts/29_fig1_data.py --runs runs --csv report/upstream_final_validation_v3.csv --out report/fig1_data.csv

R@10 comes from runs/<ds>/<model>/retrieval_image_L<leaf>.json (02_retrieval); NCR, raw CRR and the ordered
baseline come from the validator CSV, so every number here is a validated one.
"""
import argparse, csv, json, os

LEAF = {'sop': 2, 'stanford_cars': 3, 'fgvc_aircraft': 3, 'inat2021_birds': 7, 'grocery': 3, 'imagenetv2': 4, 'cifar100': 2}
NAME = {'sop': 'SOP', 'stanford_cars': 'Cars', 'fgvc_aircraft': 'Aircraft', 'inat2021_birds': 'Birds', 'grocery': 'Grocery',
        'imagenetv2': 'IN-V2', 'cifar100': 'CIFAR'}
FAMILIES = {
    'openclip_vitl14_dfn2b': ['mobileclip2_s0', 'mobileclip2_s2', 'mobileclip2_b', 'mobileclip2_s3', 'mobileclip2_s4',
                              'mobileclip2_l14', 'scratch_vitb16_dfn2b', 'openclip_vitl14_dfn2b_pca512'],
}


def r10(path):
    if not os.path.exists(path):
        return None
    d = json.load(open(path))
    return float(d['overall']['10'])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', default='runs')
    ap.add_argument('--csv', required=True)
    ap.add_argument('--out', default='report/fig1_data.csv')
    ap.add_argument('--families', nargs='*', default=list(FAMILIES))
    args = ap.parse_args()
    idx = {}
    for r in csv.DictReader(open(args.csv)):
        if not str(r.get('partition_check', 'pass')).lower().startswith(('pass', 'ok')):
            continue
        idx[(r['dataset'], r['reference'], r['setting'][len('survival_'):], int(r['level']))] = r
    rows = []
    for T in args.families:
        for ds, L in LEAF.items():
            rt = r10(os.path.join(args.runs, ds, T, f'retrieval_image_L{L}.json'))
            for s in FAMILIES[T]:
                v = idx.get((ds, T, s, L))
                rs = r10(os.path.join(args.runs, ds, s, f'retrieval_image_L{L}.json'))
                if v is None or rt is None or rs is None:
                    print(f'skip {ds}/{s}: ' + ('no validated NCR row' if v is None else 'no retrieval json'))
                    continue
                rows.append({'corpus': NAME[ds], 'dataset': ds, 'reference': T, 'student': s, 'r10_ref': rt, 'r10_student': rs,
                             'r10_ratio': rs / rt, 'crr': float(v['crr_macro']), 'baseline': float(v['baseline_ordered']),
                             'ncr': float(v['ncr_ordered']), 'coverage': float(v['cc_reference'])})
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    with open(args.out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    hi = [r for r in rows if r['r10_ratio'] >= 0.98]
    low = [r for r in hi if r['ncr'] < 0.90]
    print(f'\n{len(rows)} pairs; {len(hi)} with R@10 ratio >= 0.98; {len(low)} of those with NCR < 0.90:')
    for r in sorted(low, key=lambda r: r['ncr']):
        print(f"   {r['corpus']:9s} {r['student']:30s} ratio={r['r10_ratio']:.3f}  NCR={r['ncr']:.3f}")
    print('\nR@10 ratio, NCR and NMI-free summary per corpus (DFN):')
    for ds in LEAF:
        sub = [r for r in rows if r['dataset'] == ds and r['reference'] == 'openclip_vitl14_dfn2b']
        print(f"  {NAME[ds]:9s} " + '  '.join(f"{r['student'].replace('mobileclip2_', 'MC2-').replace('openclip_vitl14_dfn2b_', '')[:12]}:{r['r10_ratio']:.3f}/{r['ncr']:.2f}" for r in sub))
    pca = [r for r in rows if r['student'].endswith('_pca512') and r['reference'] == 'openclip_vitl14_dfn2b']
    if pca:
        print(f"\nPCA-512 (DFN, {len(pca)} corpora): raw CRR {min(r['crr'] for r in pca):.3f}-{max(r['crr'] for r in pca):.3f}, "
              f"NCR {min(r['ncr'] for r in pca):.3f}-{max(r['ncr'] for r in pca):.3f}")
    print('\ncalibration reversals (raw order differs from NCR order between two corpora, same student):')
    by = {}
    for r in rows:
        by.setdefault((r['reference'], r['student']), []).append(r)
    for (T, s), lst in by.items():
        for a in lst:
            for b in lst:
                if a['dataset'] < b['dataset'] and (a['crr'] - b['crr']) * (a['ncr'] - b['ncr']) < 0:
                    print(f"   {s:30s} {a['corpus']} raw {a['crr']:.3f} NCR {a['ncr']:.3f}  vs  {b['corpus']} raw {b['crr']:.3f} NCR {b['ncr']:.3f}")


if __name__ == '__main__':
    main()
