# DebtSense — AI Code Health & Bug-Risk Predictor

Predicts which files in a codebase are likely to have future bugs, using
machine learning trained on git history (commit frequency, code churn,
author count, past bug-fix ratio).

## What it does

1. Mines git commit history from any local repo (PyDriller)
2. Builds file-level features (churn, commit density, author count, etc.)
3. Trains a RandomForest classifier using a **temporal train/test split**
   — features come from past commits, label comes from whether a bug-fix
   commit touched that file *afterward*. This avoids data leakage and
   mimics how the model would actually be used in practice.
4. Outputs a color-coded, risk-ranked CLI report of the riskiest files

## Results (tested on the `requests` library, ~4600 commits)

- AUC: 0.884
- Strongest risk signals identified by the model: number of distinct
  authors touching a file, commit frequency, and code churn

## Key engineering decisions

- **Caught and fixed a data-leakage bug**: an early version derived the
  label directly from a feature already in the training set, producing a
  meaningless perfect score (AUC 1.0). Fixed by switching to a temporal
  split where the label is computed strictly from commits *after* the
  feature cutoff date.
- Used AUC as the primary metric over precision/recall, since the test
  set is small and imbalanced — precision/recall swing heavily with
  just 1-2 file differences.
- Filtered out files with fewer than 3 commits to reduce label noise
  from low-history files.

## How to run

Install dependencies:

\`\`\`
pip install pydriller scikit-learn pandas joblib rich
\`\`\`

Run on any local git repo:

\`\`\`
python debtsense.py <path-to-any-local-git-repo> --top 10
\`\`\`

Optional flags:

\`\`\`
python debtsense.py <repo-path> --top 5 --split 0.75
\`\`\`

## Stack

Python, PyDriller, scikit-learn, pandas, rich

## Possible extensions

- LLM layer (e.g. Claude) to explain *why* a flagged file is risky and
  suggest concrete refactors
- GitHub Action that comments risk scores directly on pull requests
- Larger/multiple repos for more statistically stable test-set metrics