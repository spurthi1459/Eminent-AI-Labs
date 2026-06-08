**`memo.md`**

```markdown
# Technical Memo: Predictive Maintenance Model

## Metric Selection: PR-AUC over ROC-AUC

In this dataset, only 0.5% of samples represent machine failures.
ROC-AUC is misleading under such severe imbalance because it
incorporates True Negatives in its calculation. With 99,500 negative
samples, even a naive model that rarely predicts failure scores
deceptively high on ROC-AUC.

PR-AUC (Precision-Recall AUC) is chosen as the primary metric
because it focuses exclusively on the minority class — how well
the model identifies actual failures. It directly answers the
business question: "Of all the failures, how many did we catch,
and how often were our alerts correct?"

F2-Score is used as a secondary metric because it weights recall
twice as heavily as precision — reflecting the business reality
that missing a failure is worse than triggering an unnecessary
maintenance check.

## Imbalance Handling Strategy

Two different strategies were used — one per model — to avoid
double-compensating for imbalance:

- **Random Forest**: SMOTE oversampling inside the pipeline.
  RF has no native imbalance parameter, so synthetic minority
  samples are generated before training.

- **XGBoost**: `scale_pos_weight=199` (99,500 negatives / 500
  positives). XGBoost handles imbalance natively by upweighting
  the minority class internally. Adding SMOTE on top would
  double-compensate and degrade performance.

## Cost-Sensitive Threshold Adjustment

When False Negative cost is 100x higher than False Positive cost,
the standard 0.5 decision threshold is no longer appropriate.

**Formula:**

```
optimal_threshold = cost_fp / (cost_fp + cost_fn)
                  = 1 / (1 + 100)
                  = 0.0099
```

**Code:**

```python
cost_fp, cost_fn = 1, 100
optimal_threshold = cost_fp / (cost_fp + cost_fn)  # 0.0099

y_proba = best_model.predict_proba(X_test)[:, 1]
y_pred_adjusted = (y_proba >= optimal_threshold).astype(int)
```

At threshold=0.0099, the model flags aggressively — precision drops
and false positives increase, but the confusion matrix shows near-zero
missed failures (FN ≈ 0). F2 score appears low at this threshold
because it still penalizes false positives — but achieving FN=0
is the explicit business requirement given the 100x cost structure.
```

---

Word count — ~280 words, within the 300 limit.

Ready to move to **Problem 3 (RAG)** now?