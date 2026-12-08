# Who Says Yes? Predicting Bank Telemarketing Success

**Author:** Isaac Samuel (individual project) · NJIT, Data Mining and Machine Learning, Project 2

> Disclosure: the code, this README, the report and the AI log were written with help from Claude, an AI agent, and reviewed by me. The full record is in `ai_log/`.

## The problem

A Portuguese bank phoned customers to sell a term deposit. Only about 1 in 9 calls ended in a "yes". If a model can rank customers by how likely they are to say yes, the bank (or any sales team) can call the best prospects first and waste fewer calls. This project builds and compares models that predict that yes/no outcome, and measures how well they rank customers.

## Dataset

- **Name:** UCI Bank Marketing, the `bank-additional-full` version
- **Source:** https://archive.ics.uci.edu/dataset/222/bank+marketing
- **Size:** 41,188 calls, 20 input columns and a yes/no target (4,640 yes = 11.3%)
- **License:** CC BY 4.0. The CSV is included in `data/`, with its hash and citation in `data/README.md`.
- **Note:** my proposal described the older `bank-full` file (45,211 rows, 16 inputs). I used the newer file because it is the one I could download and verify; it adds five economic indicators (such as the Euribor rate and the number of employed people).

## Approach

1. **Data understanding** (`scripts/02_explore.py`): class balance, "unknown" values, call duration, month and job effects.
2. **Preprocessing** (`src/common.py`): one-hot encoding of categories ("unknown" kept as its own category), standard scaling of numbers, `pdays = 999` turned into a "never contacted before" flag.
3. **Leakage control:** the `duration` column (call length) is dropped, because it is only known after the call ends.
4. **Split:** stratified 80% train / 20% test with a fixed seed (42). The test set is used once, after tuning.
5. **Models** (`scripts/03_train.py`): logistic regression, random forest, gradient boosting (scikit-learn `HistGradientBoostingClassifier`) and a neural network (`MLPClassifier`). Each is tuned with `RandomizedSearchCV` (25 settings, 5-fold stratified CV, scored by AUC) on the training data only.
6. **Analysis** (`scripts/04_analysis.py`): a leakage experiment, a time-based split, permutation importance and a cumulative gains chart. The model for these is picked by cross-validated AUC, not by test AUC.

Differences from the proposal: I used scikit-learn's gradient boosting instead of XGBoost/LightGBM, and `RandomizedSearchCV` instead of Optuna, to keep the environment small and the results reproducible.

## Results

Held-out test set (8,238 calls, 11.3% yes). Numbers from `results/full/metrics.csv`.

| Model | Test AUC | 95% CI (bootstrap) | PR-AUC | Lift in top 10% | Buyers reached by calling top 10% |
|---|---|---|---|---|---|
| Always predict the base rate | 0.500 | - | 0.113 | 0.96 | 9.6% |
| Logistic regression | 0.801 | 0.782-0.818 | 0.460 | 4.55 | 45.5% |
| Random forest | 0.818 | 0.799-0.833 | 0.495 | 4.83 | 48.3% |
| **Gradient boosting** (best CV AUC) | **0.818** | 0.800-0.834 | **0.498** | 4.83 | 48.3% |
| Neural network (MLP) | 0.803 | 0.784-0.819 | 0.477 | 4.70 | 47.0% |

Extra checks (gradient boosting, `results/full/analysis.json`):

| Check | Test AUC |
|---|---|
| Main result (random split, duration dropped) | 0.818 |
| Keeping the `duration` column (leakage) | 0.955 |
| Time-based split (train on earliest 80% of calls, test on latest 20%) | 0.636 |

What these show:
- Gradient boosting and random forest are tied and slightly ahead of logistic regression, but the confidence intervals overlap, so the gain from fancier models is small.
- Calling the top-scored 10% of customers reaches about 48% of all buyers, 4.8 times better than calling at random.
- Keeping `duration` inflates AUC to 0.955. That is leakage, not skill.
- On the time-based split AUC falls to 0.636, because the yes rate changes from 6.4% in the early calls to 30.8% in the late ones, and the economic indicators (the most important features) drift. The random-split AUC is therefore optimistic for real future use.

Figures are in `results/full/` (`fig_roc_pr.png`, `fig_gains.png`, `fig_importance.png`, `fig_eda_*.png`).

## How to reproduce

Python 3.13 (tested on 3.13). From a fresh clone:

```bash
git clone <https://github.com/isaacsamuel905/bank-marketing-ml.git>
cd bank-marketing-ml
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python run_all.py                # full run, about 10 minutes on a 2-core machine
python run_all.py --quick        # reduced run, about 30 seconds, writes to results/quick/
```

`run_all.py` runs the four scripts in order and writes to `results/full/` (or `results/quick/`). All seeds are fixed and all paths are relative. No API keys are needed. Tuning times in `metrics.csv` vary by machine; every other number should match to rounding. The quick run trains on 30% of the training data with fewer tuning trials, so its numbers are lower and are not the reported results.

## Repository layout

```
README.md  requirements.txt  run_all.py
data/      dataset + data/README.md (source, license, hash)
src/       common.py (loading, preprocessing, models, metrics)
scripts/   01_get_data.py  02_explore.py  03_train.py  04_analysis.py
results/   full/ (reported results), quick/ (not committed)
report/    report.md (findings, what worked, what did not)
ai_log/    ai_log.md (prompts and what I kept or fixed)
slides/    final presentation
```

## Limitations

- The economic indicators describe the period of the campaign, not the customer, and they dominate the model. Performance on future campaigns would likely be closer to the time-split result.
- The model ranks customers; it does not choose a calling cutoff or model the cost of a call.
- Model differences are small; I did not run a paired significance test.
