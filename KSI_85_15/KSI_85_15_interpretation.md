# Toronto KSI | Chima’s 85:15 results

The holdout contained 1,154 collisions, including 163 fatalities. A majority-only prediction would reach 85.9% accuracy with no fatal detections.

- **Training CV leader:** Random Forest (balanced), fatal F1 0.577 (fold SD 0.014). At cutoff 0.5 it detected 95 of 163 fatal collisions and flagged 60 non-fatal collisions as fatal.
- **Highest observed test F1:** Random Forest (balanced), 0.597, with precision 0.613 and recall 0.583. This is a descriptive holdout comparison. Model configurations were selected using training folds.
- **Best test ranking by average precision:** Random Forest (unweighted), AP 0.614 versus a fatal prevalence of 0.141.

### Weighting trade-offs
- Logistic Regression: fatal recall 0.429 → 0.834; fatal precision 0.686 → 0.397 (unweighted → balanced; each variant tuned separately).
- Decision Tree: fatal recall 0.460 → 0.687; fatal precision 0.652 → 0.424 (unweighted → balanced; each variant tuned separately).
- Random Forest: fatal recall 0.307 → 0.583; fatal precision 0.746 → 0.613 (unweighted → balanced; each variant tuned separately).
- Neural Network: fatal recall 0.564 → 0.472; fatal precision 0.561 → 0.517 (unweighted → balanced; each variant tuned separately).

### Predictors and limitations
The five largest balanced Random Forest impurity importances were has_safety_equipment_used, has_safety_unknown, max_age, year, mean_age. Impurity importance may favour continuous features. The predictor CSV also gives signed Logistic Regression coefficients and Decision Tree impurity scores.

These results describe severity among recorded KSI collisions. Road-user actions and some safety features are observed retrospectively. Sparse categories and missing fields can affect the estimates. Feature associations do not establish causes. The random split does not establish performance on future years, and the team's other test partitions may overlap with this one.
