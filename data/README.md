# Input format

One `.npz` file per cohort (`numpy.savez`), with rows = participants in the same order in every array.

| key | shape | description |
|---|---|---|
| `sdc` | (n, 246) | regional structural disconnection on the Brainnetome 246-region atlas, in atlas order (see `codis/brainnetome246.csv`) |
| `age` | (n,) | age in years (covariate) |
| `sex` | (n,) | sex coded 0/1 (covariate) |
| `ph_<name>` | (n,) | one array per phenotype to map; use `NaN` for missing values. Phenotypes present in both cohorts are analysed. `ph_age` and `ph_sex` may be included to map age and sex themselves. |
| `retained` | (n,) | optional 0/1 mask for a sensitivity cohort (used with `--use-mask`) |

Phenotypes in the paper: `age, sex, htn, fbg, tc, tg, hdl, ldl, ua, crp, lacune, cmb, epvs, csvd, moca`.
TG and CRP were log-transformed.

Maps are adjusted for age, age², sex (dropping whichever is the phenotype) and global disconnection
(the row mean of `sdc`).

The real cohort files are not distributed. `scripts/make_demo_data.py` writes synthetic files in this format.
