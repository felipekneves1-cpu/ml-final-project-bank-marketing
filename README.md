# Predicting the Success of Bank Telemarketing Calls — Reproduction of Moro et al. (2014)

**Machine Learning Final Project (individual) — CICCC Data Science program**
Author: Felipe Kuerten Neves

## Summary

This project reproduces the main methodology of:

> Moro, S., Cortez, P. & Rita, P. (2014). *A data-driven approach to predict the success of bank telemarketing.* Decision Support Systems, 62, 22–31. https://doi.org/10.1016/j.dss.2014.03.001 (open-access version: https://repositorio.iscte-iul.pt/bitstream/10071/9499/5/dss_v3.pdf)

The goal is to predict whether a client will subscribe to a bank term deposit after a telemarketing call. As in the paper, four models are compared — Logistic Regression (LR), Decision Tree (DT), Support Vector Machine (SVM) and a Neural Network (an ensemble of 7 MLPs) — using **AUC** and **ALIFT** (area under the cumulative LIFT curve). An independent contribution then tests feature selection on the socio-economic indicators, MLP architecture/regularization and class-imbalance handling.

## Dataset

- **Source:** UCI Machine Learning Repository — Bank Marketing: https://archive.ics.uci.edu/dataset/222/bank+marketing
- **File used:** `bank-additional-full.csv` (inside `bank-additional.zip`), separator `;`
- 41,188 contacts (May 2008 – November 2010), 20 input features, binary target `y` (11.27% "yes"). Rows are ordered by date.
- **Access:** the notebook downloads the file automatically from UCI. If the download fails, it asks you to upload the CSV manually. The data is not stored in this repository.

## How to run

1. Open `FinalProject.ipynb` in Google Colab (or Jupyter with the packages in `requirements.txt`).
2. Run all cells (Runtime → Run all). The dataset is downloaded automatically.
3. Run time with the default settings (`RUN_GRID = False`, `RUN_EXPERIMENTS = False`): about 30–35 minutes on a standard Colab CPU. These flags reuse the hyperparameters and validation results of the full search, which are printed in the notebook. Set them to `True` to repeat the full search (about 1.5 extra hours).

## Method

1. **EDA:** data quality, target imbalance, success rate over time, socio-economic indicators, correlations.
2. **Preprocessing:** removed 12 duplicated rows; dropped `duration` (only known after the call → data leakage); created `contacted_before` from `pdays` (999 → -1); one-hot encoding for categorical features and standardization for numeric features, **fitted on training data only**.
3. **Time-ordered split (no shuffling):** 70% train / 15% validation / 15% test.
4. **Baseline (paper methodology):** LR, DT, SVM (RBF) and NN (1 hidden layer, logistic activation, lbfgs, ensemble of 7 networks). Evaluated with (a) a static split and (b) a **rolling window** as in the paper (W = 20,000 most recent contacts, retrained every K = 500 contacts). Hyperparameters were chosen on the validation period.
5. **Independent contribution:** (1) socio-economic feature selection, (2) MLP architecture and L2 regularization, (3) random oversampling of the "yes" class, (4) final model with 7 seeds + permutation importance.

## Results (test period)

| Model | Paper (test AUC) | Static split (test AUC) | Rolling window (test AUC) | Rolling window (test ALIFT) |
|---|---|---|---|---|
| LR | 0.715 | 0.576 | 0.670 | 0.604 |
| DT | 0.757 | 0.539 | 0.675 | 0.608 |
| SVM | 0.767 | 0.457 | 0.684 | 0.613 |
| **NN (baseline)** | **0.794** | 0.595 | **0.697** | **0.621** |
| NN improved (my contribution) | – | – | 0.686 | 0.615 |

Main findings:

- **Change over time is the key issue.** The share of "yes" grows from 5.6% (train) to 10.6% (validation) and 38.5% (test), and socio-economic values in the test period are outside the training range. A static split fails (SVM below random); the paper's rolling window fixes this for every model.
- **The neural network is the best model**, as in the paper, but all values are lower than the paper's because the public data is smaller, has fewer features and only covers 2008–2010.
- **Contribution:** keeping only `euribor3m` and a (16, 8) MLP with L2 penalty improved validation AUC (0.656 → 0.664) but not test AUC (0.686 vs. 0.697). Removing all macro features hurt; oversampling did not help. Small validation gains did not carry over to a period with a very different share of "yes".
- **Permutation importance** (final model): `contacted_before`, `month`, `pdays`, `contact` and `previous` are the most important features in the test period.

## Deviations from the paper

- Public subset of the data: 41,176 contacts (2008–2010) instead of 52,944 (2008–2013), and fewer features (no bank-internal features; only the 5 socio-economic indicators overlap).
- Rolling window with K = 500 instead of K = 10, to keep run time feasible in Colab.
- scikit-learn `lbfgs` (max_iter = 100) as an approximation of the BFGS training used in the paper.

## Repository structure

```
FinalProject.ipynb   # full notebook with all outputs (EDA, preprocessing, baseline, contribution, results)
requirements.txt     # Python packages and versions
README.md            # this file
```

Running the notebook also creates a `results/` folder with the tables (CSV: rolling-window baseline, contribution experiments, final comparison) and figures (PNG: ROC and LIFT curves, test AUC comparison, permutation importance). All of them are also shown in the notebook outputs.

## Acknowledgements

- Paper: Moro, Cortez & Rita (2014). Dataset: UCI Machine Learning Repository (Moro et al., 2014).
- **AI assistance:** Claude (Anthropic) was used to help plan the project, write and review code, and draft documentation. All code was run and all reported results come from the notebook in this repository.
