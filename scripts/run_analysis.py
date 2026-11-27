"""Run the main analyses of the paper on two cohorts.

    python scripts/run_analysis.py --a data/youyi.npz --b data/kailuan.npz --out outputs/results.json

Each input file follows data/README.md. Steps:
  1. reproducibility of hypergraphs learned independently in each cohort (ARI, k = 6 and 40);
  2. pre-specified choice of k in each discovery cohort (split-half rule, Algorithm 2 stage 1);
  3. frozen confirmatory test in both directions (Algorithm 2 stage 2);
  4. per-phenotype replication with the frozen hypergraph;
  5. fingerprint geometry and axes on a 40-hyperedge hypergraph.
Use --quick for a fast smoke test (fewer splits, random partitions and bootstraps).
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import codis  # noqa: E402
from codis import fingerprints  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--a', required=True, help='cohort A .npz')
    ap.add_argument('--b', required=True, help='cohort B .npz')
    ap.add_argument('--name-a', default='A')
    ap.add_argument('--name-b', default='B')
    ap.add_argument('--out', default='outputs/results.json')
    ap.add_argument('--use-mask', action='store_true', help="restrict to rows with retained==1 (after-exclusion cohorts)")
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()

    A = codis.Cohort.from_npz(args.a, args.name_a, args.use_mask)
    B = codis.Cohort.from_npz(args.b, args.name_b, args.use_mask)
    phen = [p for p in A.phenotypes if p in B.phenotypes]
    splits, n_rand, n_boot = (8, 64, 32) if args.quick else (40, 2048, 1024)
    anat = codis.groupings()
    SA = A.sdc if A.mask is None else A.sdc[A.mask]
    SB = B.sdc if B.mask is None else B.sdc[B.mask]
    out = dict(phenotypes=phen, n=dict(a=int(len(SA)), b=int(len(SB))), settings=dict(splits=splits, n_random=n_rand, n_boot=n_boot))
    t0 = time.time()

    print('1) Reproducibility of independently learned hypergraphs')
    out['ari'] = {}
    for k in (6, 40):
        la, lb = codis.build_hypergraph(SA, k), codis.build_hypergraph(SB, k)
        rng = np.random.default_rng(args.seed)
        null = [codis.adjusted_rand_index(rng.permutation(la), lb) for _ in range(200)]
        out['ari'][k] = dict(ari=codis.adjusted_rand_index(la, lb), null_p95=float(np.percentile(null, 95)))
        print(f'   k={k}: ARI={out["ari"][k]["ari"]:.3f} (random 95th pct {out["ari"][k]["null_p95"]:.3f})')
    CA, CB = codis.codisconnection_matrix(SA), codis.codisconnection_matrix(SB)
    iu = np.triu_indices(CA.shape[0], 1)
    out['residual_matrix_r'] = float(np.corrcoef(CA[iu], CB[iu])[0, 1])
    print(f'   residual co-disconnection matrices r={out["residual_matrix_r"]:.3f}')

    out['protocol'] = {}
    for disc, rep, dn, rn, S in ((A, B, args.name_a, args.name_b, SA), (B, A, args.name_b, args.name_a, SB)):
        print(f'2) Choose k in {dn} (discovery cohort only)')
        k_star, curve = codis.choose_k(disc, phen, splits=splits, seed=args.seed)
        labels = codis.build_hypergraph(S, k_star)
        print(f'3) Frozen test {dn} -> {rn} with k={k_star}')
        res = codis.frozen_test(disc, rep, phen, labels, anat, n_random=n_rand, n_boot=n_boot, seed=args.seed)
        print(f'   hyperedges {res["hyperedges"]:.3f} | regions {res["region"]:.3f} | lobes {res["lobe"]:.3f} | '
              f'gyri {res["gyrus"]:.3f} | L-R pairs {res["homolog"]:.3f} | random {res["random_mean"]:.3f} (p={res["p_random"]:.3f})')
        _, per = codis.replication(codis.all_maps(disc, phen, labels), codis.all_maps(rep, phen, labels))
        _, per_reg = codis.replication(codis.all_maps(disc, phen), codis.all_maps(rep, phen))
        out['protocol'][f'{dn}->{rn}'] = dict(k_star=int(k_star), choose_k=curve, frozen=res,
                                               labels=labels.tolist(), per_phenotype=dict(hyperedges=per, regions=per_reg))

    print('5) Fingerprints (40 hyperedges learned in cohort B)')
    lab40 = codis.build_hypergraph(SB, 40)
    MA, MB = codis.all_maps(A, phen, lab40), codis.all_maps(B, phen, lab40)
    nondemo = [p for p in phen if p not in ('age', 'sex')]
    a1, a2, ea = fingerprints.axes(MA, nondemo)
    b1, b2, eb = fingerprints.axes(MB, nondemo)
    _, evp = fingerprints.pooled_scores(MA, MB, nondemo)
    out['fingerprints'] = dict(geometry_r=fingerprints.similarity_geometry(MA, MB, phen),
                               axis_loading_r=[float(np.corrcoef(a1, b1)[0, 1]), float(np.corrcoef(a2, b2)[0, 1])],
                               pooled_explained=evp[:3].tolist())
    print(f'   geometry r={out["fingerprints"]["geometry_r"]:.3f}, axis loadings r={out["fingerprints"]["axis_loading_r"]}')

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump(out, open(args.out, 'w'), indent=1, default=float)
    print(f'Done in {time.time() - t0:.0f}s -> {args.out}')


if __name__ == '__main__':
    main()
