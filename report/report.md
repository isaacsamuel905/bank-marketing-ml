# Report: Predicting Bank Telemarketing Success

Isaac Samuel · NJIT Data Mining and Machine Learning · Project 2

## 1. Goal

Predict whether a bank customer subscribes to a term deposit after a sales call, and rank customers so the likeliest buyers are called first. Success was defined in the proposal as beating a logistic regression baseline on AUC and PR-AUC, and showing how many buyers are reached by calling fewer people. Only 11.3% of calls succeed, so plain accuracy is misleading (always saying "no" is 88.7% accurate).

## 2. Data

UCI Bank Marketing (`bank-additional-full`): 41,188 calls, 20 inputs, no missing values, but several columns use "unknown" (for example 8,597 in `default` and 1,731 in `education`). I kept "unknown" as its own category. 12 rows are exact duplicates; I left them in because the data has no customer ID, so identical rows may be different customers.

Findings from exploring the data:
- The yes rate varies a lot by month (about 6% in May but above 40% in March, September, October and December) and by job (students and retirees buy most).
- Call duration is very different for buyers (553 s on average) and non-buyers (221 s). It is only known after the call, so it cannot be used to decide whom to call. I dropped it.
- 96% of customers were never contacted in an earlier campaign (`pdays = 999`), so I added a "contacted before" flag.

## 3. Method

Stratified 80/20 split with a fixed seed. Four models (logistic regression, random forest, gradient boosting, neural network), each tuned with 25 random settings and 5-fold cross-validation on the training data, scored by AUC. The test set was used once at the end. Metrics: AUC, PR-AUC, lift and share of buyers reached in the top 10% of scores, with bootstrap confidence intervals for AUC.

## 4. Results

| Model | Test AUC | PR-AUC | Buyers reached in top 10% |
|---|---|---|---|
| Logistic regression | 0.801 | 0.460 | 45.5% |
| Random forest | 0.818 | 0.495 | 48.3% |
| Gradient boosting | 0.818 | 0.498 | 48.3% |
| Neural network | 0.803 | 0.477 | 47.0% |

Gradient boosting had the best cross-validated AUC, so it was the model I analyzed further. It beat the logistic regression baseline by 0.017 AUC. The 95% intervals (about plus or minus 0.017) overlap, so I would call the improvement small and not clearly proven. Calling the top 10% of customers by score reaches about 48% of all buyers.

## 5. What worked and what did not

**Worked.**
- Dropping `duration`. As a test I kept it: AUC rose to 0.955, which would have looked impressive and been useless in practice.
- Tuning plus tree models gave a modest, consistent gain over logistic regression.
- Using cross-validated AUC (not test AUC) to choose the model kept the test set clean.

**Did not work, or is weaker than it looks.**
- The neural network did not beat the simpler models.
- The most important features are economic indicators (`nr.employed`, `emp.var.rate`, `euribor3m`), which describe when the call happened rather than who the customer is. On a time-based split (train on the earliest 80% of calls, test on the latest 20%) AUC fell to 0.636. The yes rate in that late period was 30.8% versus 6.4% in the early period, so the world changed. The random-split result of 0.818 is therefore optimistic for future campaigns.
- I did not model call costs or choose a calling cutoff, and I did not run a significance test between models.

## 6. Working with an AI coding agent

Disclosure: this report was drafted with Claude, an AI agent, and reviewed by me.

- The agent was fast at producing a clean project structure and the tuning code, and it ran the whole pipeline for me.
- It caught that the dataset it could download was a different version than my proposal described (41,188 rows and 20 inputs, not 45,211 and 16). I only know this because the agent checked the file instead of trusting my slides.
- Its first plotting code crashed on a library API detail and had to be fixed.
- It switched two tools from my proposal (scikit-learn boosting instead of XGBoost, `RandomizedSearchCV` instead of Optuna) to keep the setup small and the results repeatable.
- The code and this write-up came mostly from the agent. My part was choosing the topic, directing the work and checking the results.
