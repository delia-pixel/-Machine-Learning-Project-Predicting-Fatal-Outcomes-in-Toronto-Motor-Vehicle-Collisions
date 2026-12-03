# Toronto KSI collision severity on an 85:15 split

Chima Adimchinobi’s analysis complements the team’s 70:30 experiment. It compares logistic regression, decision trees, random forests, and neural networks on a stratified split at the collision level.

## Run the analysis

Install JupyterLab, pandas, NumPy, scikit-learn, Matplotlib, and threadpoolctl. Open JupyterLab from this directory, open the notebook, and run all cells. The two input CSVs are snapshots of the team’s EDA outputs. The notebook writes results, candidate scores, feature importance, and charts here.

The balanced random forest detected 95 of 163 fatal collisions in the holdout, with a fatal-class F1 of 0.597. These results describe historical severity associations among recorded KSI collisions.

The Toronto Police Service KSI dataset is distributed via Toronto Open Data. See the team README and the interpretation notes for context.
