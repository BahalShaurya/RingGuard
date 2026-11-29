# Model risk note: RingGuard mule-account model

**Status: student prototype, synthetic data only. Not validated for production use.**
Numbers are not repeated here, because they would go stale; each section points to the
script-generated report that holds them.

## 1. Purpose and intended use
- **What it does:** ranks accounts by the probability of acting as a money mule, so analysts
  review the riskiest rings first. Rings are then formed by clustering (`src/rings.py`).
- **Decision role:** decision support only. The model and the LLM assistant never decide; an
  analyst decides, and any STR draft needs a second analyst's approval.
- **Out of scope:** automatic blocking or debit holds, customer-facing decisions, credit
  decisions, real customer data.

## 2. Data
- A seeded synthetic generator (`src/generate.py`) with six injected typologies and deliberate
  legitimate look-alikes (shopkeepers, traders, chit groups, remitters, families, group
  collectors, informal sellers, quiet secondary accounts, dormant accounts that wake up).
- **Main limitation:** the model learns the generator's idea of fraud. Patterns the generator
  does not produce (new typologies, real behavioural noise, data errors) are not represented.
  Results show the method works on this data, not that it would work on a real bank's data.
- **Labels:** ground truth is perfect and complete, unlike reality. `reports/phase4_model.md`
  includes a sensitivity run where 30% of training rings are unlabelled.

## 3. Design
- XGBoost on 52 behavioural and graph features (`src/features.py`), fixed hyperparameters,
  `n_jobs=1` for reproducibility.
- Time split: train on the first 84 days, test on a window of equal length ending at the data's
  end. Test positives are only rings that start after the training cutoff; mules known in
  training are removed from the test set.
- Thresholds are chosen on out-of-fold training predictions (ring-grouped folds) and never on
  the test window.
- Baselines: rule count and logistic regression, in the same report.

## 4. Performance (see `reports/phase4_model.md`, `reports/phase5_rings.md`)
- Account level: PR-AUC, precision@k, recall@k and the threshold metrics, with 95% intervals
  from a bootstrap over whole rings.
- Ring level: rings fully recovered in one record, fully recovered across records, and at least
  partly recovered.
- **Small test set:** the test period holds only a few rings (the count is in the report), so
  one ring more or less moves ring-level percentages a lot. Read the intervals, not the point
  estimates.
- **Synthetic optimism:** account-level PR-AUC is high. The Phase 4 difficulty check was
  triggered once and the generator was made harder, but any synthetic benchmark is easier than
  production.

## 5. False-positive cost
- `reports/phase4_model.md` reports false positives per 100 alerts at the chosen threshold.
- **Operational cost:** each false positive costs analyst time.
- **Customer harm:** in a real bank a false positive could lead to a debit hold or account
  freeze on an innocent customer. RingGuard performs no such action, but any deployment that
  links alerts to holds must weigh this harm and give affected customers a route to redress.
- The label-coverage sensitivity run shows that incomplete labels mainly hurt the *threshold*:
  precision at the chosen threshold falls more than PR-AUC does. Threshold policy needs
  periodic review against confirmed outcomes.

## 6. Bias and fairness (see `reports/model_risk_metrics.md`)
- False positives are broken down by account type, account age (opened inside the window or
  established) and activity quartile.
- **Finding at the time of writing:** the least active quartile had the highest false-positive
  rate. Quiet accounts (students, elderly, low-income or secondary accounts) are more likely to
  be flagged wrongly. Re-check the report after any regeneration.
- **New accounts:** account age is a feature. Mules are often freshly opened accounts, so new
  legitimate customers carry more risk of being flagged. Its effect should be monitored.
- **Merchants:** the merchant segment showed no false positives on a small sample. This most
  likely reflects how cleanly the generator separates fake-merchant mules from real
  shopkeepers, and should not be relied on.
- No protected attributes (gender, religion, caste, region) exist in the data, so direct
  discrimination cannot be measured here. In real data, proxies (location, device type,
  language) would need testing.

## 7. Drift and robustness
- `reports/model_risk_metrics.md` reports PSI for the top features between the train and test
  snapshots. It is near zero only because the generator is stationary. **It says nothing about
  real-world drift.** There is no drift monitoring in the prototype.
- Adversarial robustness (delays, split amounts, extra mule hops) is measured in Phase 11
  (`reports/phase11_adversarial.md`). Criminals adapt, so expect decay over time.

## 8. Explainability
- SHAP values per account are shown in the dashboard ("Why flagged") alongside the rules that
  fired. SHAP explains the model's arithmetic, not causation; analysts should treat it as a
  pointer to evidence, not as evidence.

## 9. Controls around the model
- Reproducibility: the full pipeline is deterministic (`reports/phase6_determinism.md`).
- Audit: every analyst action, summary, draft and approval is in the hash-chained audit log.
- Maker-checker for STR drafts, enforced in the ORM and the database.
- Tests: `pytest` covers leakage (no future data, no labels in features), split hygiene,
  determinism, audit tamper detection and maker-checker bypass attempts.

## 10. Known limitations (summary)
Synthetic data; perfect labels except in the sensitivity run; small number of test rings; no
real-time streaming; no authentication or role-based access; no drift monitoring; no
production validation; illustrative STR layout that is not FIU-IND-conformant; LLM path
tested against mocks unless the README states otherwise.
