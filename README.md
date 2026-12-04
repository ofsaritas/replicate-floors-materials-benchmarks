# Replicate floors in materials benchmarks

Code, protocol, out-of-fold predictions and result tables for the study

> Ö. F. Sarıtaş, *Replicate floors in materials benchmarks: bounds, estimator choice and floor-adjusted skill for superconducting critical temperature and band gaps.*

Repository: https://github.com/ofsaritas/replicate-floors-materials-benchmarks

## The audit function

`kod/floor_audit.py` is self-contained (NumPy and pandas only). Give it targets, an identifier of identical inputs and out-of-fold predictions:

```python
import sys; sys.path.insert(0, "kod")
from floor_audit import floor_audit

tab = floor_audit(y, groups, {"LightGBM": [p_seed0, p_seed1], "Training mean": [m_seed0, m_seed1]},
                  reference="Training mean")
print(tab[["learner", "rmse_rep", "rmse_ceiling", "share_D", "E", "S", "S_D", "S_D_lo", "S_D_hi"]])
```

On rows whose input occurs at least twice it returns

| Column | Meaning |
|---|---|
| `D` | within-group mean square, a lower bound for the squared error of every function of the input on these rows |
| `F` | row-weighted unbiased group variance, an estimate of the loss for a new report |
| `rmse_ceiling` | `sqrt(D)` |
| `E` | `MSE - D`, the reducible error |
| `S` | ordinary skill, `1 - MSE / MSE_ref` |
| `S_D` | floor-adjusted skill, `(MSE_ref - MSE) / (MSE_ref - D)` |
| `*_lo`, `*_hi` | 95% percentile intervals from a bootstrap over replicated groups |

Predictions must be out of fold, and folds should keep every group in one fold. The reference is meant to be an out-of-fold training mean on the same folds.

## Layout

| Folder | Content |
|---|---|
| `kod/` | all analysis scripts (`e*.py` per experiment, `ortak05.py` shared loading, `gen_q1.py` tables, `sekil_q1.py` figures, `x_all.py`, `x_sim.py`, `dsc_ek.py`, `noiseestimator_uci.py` estimator comparison, simulation and further analyses, `gen_elsevier.py` tables and Figure 1) |
| `protocol/` | protocol and addenda C to I, written before the respective experiments (in Turkish) |
| `DATA_MANIFEST.md`, `requirements_analysis.txt` | sources, licences and SHA-256 values of the data files; pinned packages of the estimator, simulation and further analyses |
| `results/` | Stored as zip files for upload. Unzip all of them inside `results/`. `result_tables.zip` holds the result tables (`*.csv`), the other zips hold out-of-fold predictions (`e1_oof`, `e20_oof` in two parts, `e22_sc2_oof`, `e23_oof`, `final05_oof`). |
| `dataset.zip` | Unzip in the repository root to obtain `dataset/`: band gap data (MIT) and `KAYNAK.json` with URLs, sizes and SHA-256 of every downloaded file |
| `figures/`, `logs/`, `tex/` | not included, created by `gen_q1.py`, `sekil_q1.py` and the runs |

## Data

The superconductivity data are not redistributed here. Download them into `dataset/` as described in `dataset/README.md`.

* UCI Superconductivity Data, data set 464, CC BY 4.0, doi:10.24432/C53P47
* SuperCon2, NIMS Materials Data Repository, CC BY 4.0, doi:10.48505/nims.3735
* Experimental band gaps of Zhuo, Mansouri Tehrani and Brgoch (2018), figshare doi:10.6084/m9.figshare.7289687, MIT, included
* Matbench `expt_gap`, figshare doi:10.6084/m9.figshare.9765779, MIT, included (used only to count repeats)

`results/sc2_temiz.csv` is a cleaned derivative of SuperCon2 and is shared under its CC BY 4.0 licence with attribution to the original authors.

## Running

Python 3.11, versions in `requirements.txt`. Run from the repository root, for example

```
python kod/e22_skor.py
python kod/e23_bantaraligi.py
python kod/gen_q1.py
```

Order used for the paper: `final05.py`, `e_mlp.py` → `analiz05.py` → `e_stat.py`, `e15_oksijen.py`, `e_hafif.py`, `e1_ayar.py`, `sc2_hazirla.py` → `e8_test.py`, `ozet05.py`, `e1_test.py`, `sc2_e16.py`, `sc2_e17.py`, `sc2_e18_e19.py`, `e20_dagilim.py`, `e21_cnn.py`, `e22_skor.py`, `e23_bantaraligi.py` → `gen_q1.py`, `sekil_q1.py`. The nested tuning (`e1_ayar.py`) takes many hours. Scripts skip runs whose output files already exist, so the stored predictions in `results/` are reused. Comments and file names are partly in Turkish.

## Licence

Code under the MIT licence (`LICENSE`). Data keep the licences of their sources.

## Citation

See `CITATION.cff`.


## Estimator comparison, simulation and further analyses

`kod/x_all.py` (estimators and bounds), `kod/x_sim.py` (simulation), `kod/dsc_ek.py` (comparison with 3DSC) and `kod/noiseestimator_uci.py` (Gaussian routine of the NoiseEstimator source) read `train.csv` of UCI data set 464, the SuperCon2 files, the band gap files and `3DSC_MP.csv`, whose sources, licences and SHA-256 values are in `DATA_MANIFEST.md`. Unzip the zip files of `results/` and `dataset.zip` in place first. Python packages are pinned in `requirements_analysis.txt`. These analyses are exploratory. Seed: 20261203.

`kod/noiseestimator_uci.py` runs the Gaussian routine of the NoiseEstimator source (MIT licence, commit faf4fda156d51e368a766517fda40d6bbddb1c77) on the fixed UCI rows. That source is not part of this repository: clone it from its repository and set its location in the script before running (reports/ of that repository contains a path that is invalid on Windows, so only src/ is needed).

The 20 result tables and the estimator, simulation and 3DSC analyses were regenerated byte for byte or numerically identically in a clean virtual environment on the machine on which they were produced. The scripts were not run on another machine, and the heavy experiments (nested tuning, MLP and CNN training) were not re-run.
