#!/usr/bin/env python3
"""Regenerate the paper's NCR tables from the upstream validation/reconciliation CSV (ordered-pair baseline,
mean per-seed CRR). Prints each table body as LaTeX rows plus a diff against the numbers currently in main.tex.

    python tables_from_recon.py validation.csv [--include-failed]   # failed partition checks print as -- unless the flag is given
"""
import csv, sys, re, math
from collections import defaultdict

LEAF = {'sop': 2, 'stanford_cars': 3, 'fgvc_aircraft': 3, 'inat2021_birds': 7, 'grocery': 3, 'imagenetv2': 4,
        'cifar100': 2, 'places365': 1}
NAME = {'sop': 'SOP', 'stanford_cars': 'Cars', 'fgvc_aircraft': 'Aircraft', 'inat2021_birds': 'Birds',
        'grocery': 'Grocery', 'imagenetv2': 'IN-V2', 'cifar100': 'CIFAR', 'places365': 'Places$^\\dagger$'}
ORDER = ['sop', 'stanford_cars', 'fgvc_aircraft', 'inat2021_birds', 'grocery', 'imagenetv2', 'cifar100', 'places365']
DFN, DC, L400, B32 = 'openclip_vitl14_dfn2b', 'openclip_vitl14_datacomp', 'openclip_vitl14_laion400m', 'openclip_vitb32_laion400m'


def load(path, include_failed=False):
    rows = list(csv.DictReader(open(path)))
    idx = {}
    for r in rows:
        # rows whose partition check did not pass are never used for a table cell (they print as --)
        if not include_failed and not str(r.get('partition_check', 'pass')).lower().startswith(('pass', 'ok')):
            continue
        st = r['setting']
        st = st[len('survival_'):] if st.startswith('survival_') else st
        st = st[:-5] if st.endswith('.json') else st
        key = (r['dataset'], r['reference'], st, int(r['level']))
        idx[key] = r
    return rows, idx


def f(x, nd=2, dash='--'):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return dash
    return dash if math.isnan(v) else f"{v:.{nd}f}"


def get(idx, ds, ref, student, level, col='ncr_ordered'):
    r = idx.get((ds, ref, student, level))
    return None if r is None else r.get(col)


def table_dfn(idx):
    print("% ---- Table 4: leaf NCR, DFN family (ordered-pair baseline; res. = reference coverage from concept records)")
    cols = ['mobileclip2_s0', 'mobileclip2_s2', 'mobileclip2_b', 'mobileclip2_s3', 'mobileclip2_s4', 'mobileclip2_l14',
            'scratch_vitb16_dfn2b', 'openclip_vitl14_dfn2b_pca512']
    for ds in ORDER:
        L = LEAF[ds]
        res = get(idx, ds, DFN, 'mobileclip2_s0', L, 'cc_reference') or get(idx, ds, DFN, 'mobileclip2_b', L, 'cc_reference')
        cells = [f(get(idx, ds, DFN, c, L)) for c in cols]
        print(f"{NAME[ds]} & {f(res)} & " + " & ".join(cells) + r" \\")


def table_t39b(idx):
    print("\n% ---- Table 7: second teacher (DFN-2B-39B), leaf NCR; needs runs/<ds>_t39b in the CSV")
    T2 = 'openclip_vitl14_dfn2b_s39b'
    for ds in ['stanford_cars', 'sop', 'fgvc_aircraft', 'inat2021_birds']:
        L = LEAF[ds]; d2 = ds + '_t39b'
        res = get(idx, d2, T2, 'mobileclip2_s0', L, 'cc_reference')
        cells = [f(get(idx, d2, T2, c, L)) for c in ['mobileclip2_s0', 'mobileclip2_s2', 'mobileclip2_b', 'mobileclip2_l14', T2 + '_pca512']]
        print(f"{NAME[ds]} & {f(res)} & " + " & ".join(cells) + r" \\")


def table_hier(idx):
    print("\n% ---- Table 5: retention by rank (Res. = coverage, b_T = ordered baseline, students = raw mean per-seed CRR)")
    spec = [('fgvc_aircraft', [(2, 'Family'), (3, 'Variant')]), ('inat2021_birds', [(5, 'Family'), (6, 'Genus'), (7, 'Species')]),
            ('stanford_cars', [(2, 'Model'), (3, 'Model-year')]), ('imagenetv2', [(3, 'WN depth 8'), (4, 'Class')])]
    for ds, lv in spec:
        for L, nm in lv:
            r = idx.get((ds, DFN, 'mobileclip2_s0', L))
            if r is None: print(f"% {ds} level {L} missing"); continue
            cells = [f(get(idx, ds, DFN, c, L, 'crr_macro'), 3) for c in ['mobileclip2_s0', 'mobileclip2_s2', 'mobileclip2_b']]
            print(f"{NAME[ds] if L == lv[0][0] else ''} & {nm} & {f(r['cc_reference'], 3)} & {f(r['baseline_ordered'], 3)} & " + " & ".join(cells) + r" \\")


def table_reverse(idx):
    print("\n% ---- Table 6: bidirectional leaf audit (coverage T / S, kept(S|T), kept(T|S), student-only), raw")
    for ds, st in [('inat2021_birds', 'mobileclip2_s0'), ('inat2021_birds', 'mobileclip2_b'), ('inat2021_birds', 'mobileclip2_l14'),
                   ('fgvc_aircraft', 'mobileclip2_l14'), ('sop', 'mobileclip2_l14'), ('stanford_cars', 'mobileclip2_l14'), ('imagenetv2', 'mobileclip2_l14')]:
        r = idx.get((ds, DFN, st, LEAF[ds]))
        if r is None: print(f"% {ds} {st} missing"); continue
        print(f"{NAME[ds]} & {st.replace('mobileclip2_', '').upper().replace('L14', 'L/14')} & {f(r['cc_reference'])} & {f(r['cc_student'])} & "
              f"{f(r['crr_macro'])} & {f(r['rcr_macro'])} & {100 * float(r['student_only']):.1f}\\% \\\\")


def table_families(idx):
    print("\n% ---- Table 8: cross-family replication at the leaf (DataComp B/ctrl NCR; CLIP-KD KD/noKD NCR; TinyCLIP raw CRR)")
    for ds in ORDER:
        L = LEAF[ds]
        dc = f"{f(get(idx, ds, DC, 'mobileclip_b', L))}/{f(get(idx, ds, DC, 'scratch_vitb16_datacomp', L))}"
        kd = f"{f(get(idx, ds, L400, 'clipkd_vitb16', L))}/{f(get(idx, ds, L400, 'scratch_vitb16_cc12m', L))}"
        tc = f(get(idx, ds, B32, 'tinyclip_vit63m32', L, 'crr_macro'))
        print(f"{NAME[ds]} & {f(get(idx, ds, DC, 'mobileclip_b', L, 'cc_reference'))} & {dc} & {f(get(idx, ds, L400, 'clipkd_vitb16', L, 'cc_reference'))} & {kd} & "
              f"{f(get(idx, ds, B32, 'tinyclip_vit63m32', L, 'cc_reference'))} & {tc} \\\\")


def table_ablation(idx):
    print("\n% ---- Supplement ablation (kept/ceiling at the leaf): tau x match on IN-V2 / Birds / Cars, k=15, k-means")
    studs = ['mobileclip2_s0', 'mobileclip2_s2', 'mobileclip2_b', 'scratch_vitb16_dfn2b']
    for tau in ['0.3', '0.5', '0.7']:
        for m in ['best', 'union']:
            cells = []
            for ds in ['imagenetv2', 'inat2021_birds', 'stanford_cars']:
                cells += [f(get(idx, ds, DFN, f"{s}_tau{tau}_{m}", LEAF[ds])) for s in studs]
            print(f"$\\tau$ {tau} {m} & " + " & ".join(cells) + r" \\")
    for lab, suffix in [('main, $k$=15', '_k15'), ('main, $k$-means', '_kmeans')]:
        cells = []
        for ds, tau in [('imagenetv2', '0.3'), ('inat2021_birds', '0.3'), ('stanford_cars', '0.5')]:
            cells += [f(get(idx, ds + suffix, DFN, f"{s}_tau{tau}_best", LEAF[ds])) for s in studs]
        print(f"{lab} & " + " & ".join(cells) + r" \\")
    print("% SOP tau/match sweep:")
    for tau in ['0.3', '0.5', '0.7']:
        for m in ['best', 'union']:
            print(f"$\\tau$ {tau} {m} & " + " & ".join(f(get(idx, 'sop', DFN, f"{s}_tau{tau}_{m}", 2)) for s in studs) + r" \\")


def table_matched(idx):
    print("\n% ---- D1 matched community count: teacher-matched -> own resolution (NCR)")
    studs = ['mobileclip2_s0', 'mobileclip2_s2', 'mobileclip2_b', 'mobileclip2_l14', 'scratch_vitb16_dfn2b']
    for ds in ['stanford_cars', 'fgvc_aircraft', 'imagenetv2', 'inat2021_birds', 'sop']:
        L = LEAF[ds]
        print(f"{NAME[ds]} & " + " & ".join(f"{f(get(idx, ds, DFN, s, L))} $\\to$ {f(get(idx, ds + '_matched', DFN, s, L))}" for s in studs) + r" \\")


def table_ridge(idx):
    print("\n% ---- A7 ridge recovery: NCR before -> after the map (points)")
    for ds, ref, s in [('stanford_cars', DFN, 'mobileclip2_b'), ('stanford_cars', DC, 'mobileclip_b'), ('sop', DFN, 'mobileclip2_b'), ('sop', DC, 'mobileclip_b'),
                       ('sop', DFN, 'mobileclip2_l14'), ('fgvc_aircraft', DFN, 'mobileclip2_b'), ('fgvc_aircraft', DFN, 'mobileclip2_l14'),
                       ('imagenetv2', DFN, 'mobileclip2_b'), ('inat2021_birds', DFN, 'mobileclip2_b'), ('inat2021_birds', DFN, 'mobileclip2_s0'), ('inat2021_birds', DFN, 'mobileclip2_l14')]:
        a, b = get(idx, ds, ref, s, LEAF[ds]), get(idx, ds, ref, s + '_lin', LEAF[ds])
        d = f"{100 * (float(b) - float(a)):+.1f}" if a and b else '--'
        print(f"{NAME[ds]} & {ref.split('_')[-1]} & {s} & {f(a)} & {f(b)} & {d} \\\\")


def main():
    rows, idx = load(sys.argv[1], include_failed='--include-failed' in sys.argv)
    table_dfn(idx); table_t39b(idx); table_hier(idx); table_reverse(idx); table_families(idx); table_ablation(idx); table_matched(idx); table_ridge(idx)
    # largest legacy -> ordered change among primary DFN leaf rows
    ch = [(abs(float(r['ncr_change'])), r['dataset'], r['setting']) for r in rows
          if r['reference'] == DFN and int(r['level']) == LEAF.get(r['dataset'], -1) and '_tau' not in r['setting']
          and r.get('ncr_change') not in (None, '', 'nan')]
    if ch:
        ch.sort(reverse=True)
        print("\n% largest |NCR change| legacy->ordered among primary DFN leaf rows:", [(round(a, 4), d, s) for a, d, s in ch[:5]])
    bad = [r for r in rows if not str(r.get('partition_check', 'pass')).lower().startswith(('pass', 'ok'))]
    if bad:
        seen = sorted({(r['dataset'], r['setting']) for r in bad})
        print(f"\n% WARNING: {len(bad)} rows ({len(seen)} files) with partition_check not passed:")
        for ds, st in seen:
            msg = next(r['partition_check'] for r in bad if (r['dataset'], r['setting']) == (ds, st))
            print(f"%   {ds}/{st}: {msg[:110]}")


if __name__ == '__main__':
    main()
