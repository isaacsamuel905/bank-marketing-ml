# AI-agent log

**Tool used:** Claude (Anthropic), in the Claude app with file and shell tools.
**Disclosure:** this log was drafted by the agent from the chat record and reviewed by me. I did not edit the code by hand.

## Session 1: choosing a topic and writing the proposal (Oct 2026)

| # | What I asked | What the agent produced | What I kept / changed |
|---|---|---|---|
| 1 | Pasted the Project 2 assignment and asked for the proposal slides | A 6-slide deck for the default peer-to-peer lending project | Changed topic. I did not use this version. |
| 2 | Asked if I could change the topic, then asked for sales or trading ideas | A list of options (stock direction, bank marketing, churn, and others) | Picked Bank Marketing because it matches my sales work. |
| 3 | Asked which is better, Bank Marketing or churn | A comparison; recommended Bank Marketing | Followed it. |
| 4 | Asked to rebuild the deck for Bank Marketing, then for one person | Updated 6-slide proposal deck | Presented it Oct 22; the topic was approved. |
| 5 | Asked for a 3-minute speaking script | A timed script | Used it as a base. |

## Session 2: building the final repository (Dec 2026)

| # | What I asked | What the agent produced | What I kept / changed |
|---|---|---|---|
| 6 | Pasted the final-submission requirements | Repo layout, `src/common.py`, scripts 01 to 04, `run_all.py`, `requirements.txt` | Kept as produced. |
| 7 | (agent's own check) | Found the dataset it could download is the `bank-additional-full` version: 41,188 rows, 20 inputs. My proposal said 45,211 rows and 16 inputs (the older `bank-full` file). | Kept the newer file and explained the difference in the README. |
| 8 | (agent's own check) | First plotting code crashed (`color` not accepted by the sklearn display class); the agent replaced it with manual ROC/PR plots. | Kept the fix; no hand edits. |
| 9 | (agent's choice) | Used scikit-learn's HistGradientBoosting instead of XGBoost/LightGBM and RandomizedSearchCV instead of Optuna, to keep the environment small and the results reproducible. | Kept the change; it keeps the setup small and repeatable. |
| 10 | Asked for README, report and slides | Drafts of README.md, report/report.md and the final slides | Kept the drafts as produced and added a disclosure line. |

## What I should be able to explain (the assignment says I must understand every line)

- Why `duration` is dropped, and the leakage experiment in `scripts/04_analysis.py`.
- Why the split is stratified and why the test set is used only once.
- What AUC, PR-AUC, lift and capture mean.
- Why the time-based split gives a lower AUC than the random split.
