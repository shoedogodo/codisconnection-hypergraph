# Co-disconnection hypergraphs for replicable WMH lesion mapping

Code for the paper

> **Co-Disconnection Hypergraphs Give Replicable Maps of White Matter Lesion Effects on Cognition**
> S. Yu\*, Y. Liang\*, R. Xue, X. Han, J. Sun, N. Wu, H. Lv, Y. Gao (\*equal contribution). *Under review.*

White matter hyperintensities (WMH) disconnect many grey-matter regions at once, so region-level
lesion maps are noisy and rarely replicate across cohorts. A **co-disconnection hypergraph** groups
atlas regions whose WMH-related disconnection co-varies across people beyond total lesion burden.
Each hyperedge is then used as a unit for mapping phenotypes, and the number of hyperedges is fixed
in one cohort before the maps are tested once in another.

## Contents

```
codis/                 library
  hypergraph.py        residualisation, co-disconnection matrix C, k-means hyperedges, incidence, HGNN operator, ARI
  maps.py              region- and hyperedge-level phenotype maps (t-statistics), cross-cohort replication
  protocol.py          pre-specified protocol: split-half choice of k (stage 1), frozen confirmatory test (stage 2)
  anatomy.py           lobe / gyrus / left-right-pair groupings on the Brainnetome 246 atlas (brainnetome246.csv)
  operators.py         graph and hypergraph operators built on C (kNN graph, kNN hypergraph, overlapping hyperedges)
  simulation.py        planted-signal simulation (replication vs. localisation)
  fingerprints.py      similarity geometry and principal axes of phenotype maps
scripts/
  run_analysis.py      runs the main analyses on two cohorts and writes a JSON summary
  make_demo_data.py    writes two synthetic cohorts in the input format
paper_results/         aggregate results behind the paper's tables and figures (no participant-level data)
paper_figures/         scripts that redraw Figs. 3, 4, 5, 7, 8 and 9 from paper_results/
data/README.md         input format
```

## Installation

Python ≥ 3.9.

```bash
pip install -r requirements.txt
```

## Quick start (synthetic data)

```bash
python scripts/make_demo_data.py
python scripts/run_analysis.py --a data/demo_a.npz --b data/demo_b.npz --quick
```

`--quick` uses fewer split-halves, random partitions and bootstrap resamples. Leave it out to use
the settings of the paper: 40 split-halves, 2,048 random partitions and 1,024 bootstrap resamples.

## Using the library

```python
import codis

A = codis.Cohort.from_npz('data/youyi.npz', 'Youyi')
B = codis.Cohort.from_npz('data/kailuan.npz', 'Kailuan')
phen = list(A.phenotypes)

k, curve = codis.choose_k(B, phen)                  # stage 1, discovery cohort only
labels = codis.build_hypergraph(B.sdc, k)           # frozen hyperedges
res = codis.frozen_test(B, A, phen, labels, codis.groupings())   # stage 2
print(res['hyperedges'], res['region'], res['p_random'])

hyperedge_map = codis.phenotype_map(A, 'htn', labels)   # t-statistic per hyperedge
```

## Reproducibility

The participant data cannot be shared (see *Data availability*). On the original data, this
code reproduces the paper's reported values exactly. Examples:

- The Kailuan-learned hypergraph is identical to the one in the paper: adjusted Rand index 1.000 at k = 6 and k = 40.
- Cross-cohort ARI at k = 6: 0.375.
- Split-half gains in Kailuan for k = 6, 8 and 10: 0.225, 0.195 and 0.152; k = 6 is chosen.
- Kailuan → Youyi replication: 0.607 for hyperedges vs. 0.432 for regions, 0.470 for lobes, 0.498 for gyri and 0.493 for left–right pairs.

Hyperedges are learned with scikit-learn `KMeans(k, n_init=20, random_state=0)` on the rows of
the residual co-disconnection matrix. A NumPy k-means++ fallback is used only if scikit-learn
is missing, and it can give slightly different partitions.

The gyrus baseline groups regions by name prefix (25 groups, as in the paper).
`codis.groupings(atlas_gyri=True)` gives the 24 gyri of the Brainnetome table instead.

To redraw the aggregate-data figures of the paper:

```bash
cd paper_figures
python figs_times.py      # Figs. 3, 4, 8, 9
python fig_sim.py         # Fig. 5
python fig7_clinical.py   # Fig. 7
```

Figures 2 and 6 (brain renderings, residual correlation matrices and 40-hyperedge fingerprints)
need participant-level data and the Brainnetome atlas. They can be produced with `codis` on your own data.

## Data availability

The Youyi (Beijing Friendship Hospital memory clinic) and Kailuan (community) cohorts contain
clinical data of identifiable participants. They are available from the corresponding authors on
reasonable request, subject to approval by the institutional ethics committees.

## Citation

Please cite the paper above. A BibTeX entry will be added on publication.

## License

MIT (see `LICENSE`).
