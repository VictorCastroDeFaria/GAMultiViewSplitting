# GAMVS: Genetic Algorithm for Multi-View Splitting

**Problem.** Many classifiers work better when a dataset's features are split into groups ("views") and each group gets its own model. Existing methods build these groups blindly, without considering how the models will be combined afterwards.

**What GAMVS does.** A genetic algorithm searches for the feature split that maximizes accuracy under **Dynamic View Selection (DVS)**. DVS sends each new sample to the single view in which that sample is easiest to classify. To our knowledge, GAMVS is the first feature-partitioning method designed specifically for DVS.

This repository contains the full experimental code of:

> Faria, V. C. N., Cruz, R. M. O., Sabourin, R., Lorena, A. C. **Optimizing view generation in classification datasets.** *2025 International Joint Conference on Neural Networks (IJCNN)*, IEEE. [doi:10.1109/IJCNN64981.2025.11228428](https://doi.org/10.1109/IJCNN64981.2025.11228428)

It is also the core of the PhD thesis *A Genetic Feature Set Partitioning Approach in Multi-View Learning with Dynamic View Selection* (ITA / Unifesp, 2026).

---

## Key results

The full benchmark covers 40 public datasets, 5, 10 and 20 views, and 10-fold cross-validation × 10 seeds (100 runs per method and dataset).

| Comparison (kNN, accuracy, mean-based kDN) | Result |
|---|---|
| GAMVS vs. single-view kNN (5 views) | GAMVS more accurate on **36 of 40 datasets**, gains of up to **+59%** |
| GAMVS vs. Random FSP, Attribute Clustering, OFSP and single-view, at 5, 10 and 20 views | **12 of 12 comparisons significant at the 1% level** (Sign Test) |
| Average rank (Friedman + Nemenyi critical-difference diagrams) | GAMVS **ranked first**, statistically superior to every competitor |

<!-- Add the critical-difference diagram for 5 views (thesis Fig. 5.2) here: -->

<p align="center">
  <img src="docs/signtest_accuracy_entropy_5views.png" alt="Sign Test, 5 views" width="700"><br>
  <em>Figure 1. Sign Test, 5 views (kNN, accuracy, entropy-based kDN): number of datasets where GAMVS wins, ties and loses against each competitor. Vertical lines mark the number of wins needed for significance at 10%, 5% and 1%; GAMVS passes the 1% line against every competitor. "Random DVS" is a random feature split combined with DVS.</em>
</p>

<p align="center">
  <img src="docs/cd_accuracy_entropy_5views.png" alt="Critical-difference diagram, 5 views" width="700"><br>
  <em>Figure 2. Critical-difference diagram, 5 views (Friedman + Nemenyi). Lower rank is better; methods joined by a bar are not significantly different.</em>
</p>


**Limitations.** The gains are consistent only when kNN is used both to guide the optimization and to make the final predictions. Single-view kNN remains better on 4 datasets: sonar, gina_prior and the two hill-valley sets.

---

## How it works

**Pipeline:** genetic algorithm → feature split into views → one kNN per view → Dynamic View Selection.

1. **Encoding.** Each candidate solution is an integer vector with one gene per feature. Each gene's value is the view that receives that feature. Views are relabelled by order of first appearance, so equivalent splits share one encoding.
2. **Fitness.** The algorithm trains one kNN per view. For each validation sample it estimates the sample's difficulty in every view and predicts with the easiest one. The fitness is the accuracy (or F1 score) of these predictions.
3. **Difficulty estimate.** We use *k-Disagreeing Neighbors* (kDN), the fraction of a sample's k = 7 nearest neighbours that belong to another class. Test samples have no label, so kDN is estimated from their training neighbours, either by the mean or by an entropy-based estimator.
4. **Overfitting control.** The training fold is re-split 70/30 (stratified) at every generation. The test fold is never seen during optimization.
5. **Search.** The GA uses tournament selection, two-point crossover, creep mutation and elitism.

**GA parameters:** population 20, 50 generations, crossover rate 0.5, mutation rate 0.05, elitism 2, random seed 15.

**Baselines included:**
- Random Feature Set Partitioning (FSP), embedded in every baseline script
- Attribute Clustering (AC, k-Means on features)
- Optimal Feature Set Partitioning (OFSP)
- Single-view learning (all features, one model)

An **unconstrained variant** is also included (Appendix A below). It starts from 20 views and lets the GA reduce the number of views during the search.

---

## Quick start

Requires Python 3.9–3.12 (the pinned NumPy 1.26 does not support newer versions).

```bash
git clone https://github.com/VictorCastroDeFaria/GAMultiViewSplitting.git
cd GAMultiViewSplitting
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The 40 preprocessed datasets are already in `allSelectedCsvSets/` (CSV format).

> ⚠️ The full benchmark runs 100 optimizations per dataset, method and number of views. Expect it to take a long time on a single machine. Adjust the number of parallel jobs in the `runJobs*.py` scripts to match your hardware.

---

## Running the experiments

The pipeline has four stages. The first two optimize the feature splits; the last two evaluate them on the held-out test folds.

### 1. Generate the optimization commands

| Method | Command | Output folder |
|---|---|---|
| GAMVS | `python argparseGeneratorScoreMetric.py` | `ScoreMetric_OptimizationCommands/` |
| OFSP | `python argparseGeneratorOFSP.py` | `OFSP_OptimizationCommands/` |
| AC | `python argparseGeneratorAC.py` | `AC_OptimizationCommands/` |

Each output folder has one subfolder per number of views (`5_views`, `10_views`, `20_views`). The subfolders are further split by configuration:
- **GAMVS:** 4 configurations, combining the optimization metric (accuracy or F1) with the kDN estimator (mean or entropy).
- **OFSP:** 2 configurations, one per optimization metric.
- **AC:** no further configuration.

Each dataset gets 10 command files with 10 commands each, one per fold and seed (100 runs).

### 2. Run the optimizations

| Method | Command |
|---|---|
| GAMVS | `python runJobsScoreMetric.py` |
| OFSP | `python runJobsOFSP.py` |
| AC | `python runJobsAC.py` |

Results are saved as `.json` files in new folders prefixed `Results_`. Each file holds the optimized feature split, the random-FSP split and their validation scores.

### 3. Generate the learning (test) commands

```bash
python jsonDismemberment.py --folder <Results_folder>
```

This splits each results file into one file per experiment (folder `DISMEMBER/`). It also writes the matching evaluation commands (folder `learningCommands/`).

### 4. Run the evaluation

```bash
python runJobsLearning.py
```

Final accuracy and F1 scores on the test folds are saved in folders prefixed `LEARNING_`. These are the numbers reported in the paper.

### Appendix A: unconstrained GAMVS

```bash
python argparseGeneratorUnconstrained.py   # generate commands
python runJobsUnconstrained.py             # run optimization
```

Then follow stages 3 and 4 as above.

---

## Repository map

| File | Role |
|---|---|
| `syntheticIntegerScoreMetric.py` | GAMVS experiment for one fold (fixed number of views) |
| `syntheticIntegerScoreMetricUnconstrained.py` | GAMVS experiment for one fold (variable number of views) |
| `OFSPbaseline.py`, `ACbaseline.py` | Baseline experiments (OFSP; Attribute Clustering with k-Means) |
| `mainOptimizationFunctions.py` | Core library: solution encoding, GA operators, fitness function, DVS, majority vote, OFSP |
| `hardnessFunctions.py` | kDN instance hardness and its mean/entropy estimators for unlabelled samples |
| `learningFunctions.py` | Final aggregation on test folds: DVS, majority vote and stacking |
| `learningSeparately.py` | Evaluates one experiment on its test fold (commands written by `jsonDismemberment.py`, run by `runJobsLearning.py`) |
| `argparseGenerator*.py`, `runJobs*.py` | Command generation and parallel job execution |
| `jsonDismemberment.py`, `fileUtilities.py`, `folderEraser.py` | Results handling and housekeeping |
| `allSelectedCsvSets/` | The 40 preprocessed benchmark datasets |

---

## Citation

If you use this code, please cite:

```bibtex
@inproceedings{Faria2025optimizing,
  author    = {Faria, Victor Castro Nacif de and Cruz, Rafael M. O. and Sabourin, Robert and Lorena, Ana Carolina},
  title     = {Optimizing view generation in classification datasets},
  booktitle = {2025 International Joint Conference on Neural Networks (IJCNN)},
  pages     = {1--8},
  publisher = {IEEE},
  year      = {2025},
  doi       = {10.1109/IJCNN64981.2025.11228428}
}
```

## Acknowledgements

This work was funded by the São Paulo Research Foundation (FAPESP). It was carried out at the Instituto Tecnológico de Aeronáutica (ITA) and Unifesp, in collaboration with the École de Technologie Supérieure (ÉTS), Montreal.

## License

GNU General Public License v3.0. See [LICENSE](LICENSE).