---
name: verify
description: Runs the kaggle_portfolio CLI offline through manage.sh (build the dataset CSVs, validate every metadata file, print the digest) and checks the output, with no Kaggle credentials.
---

# Verify the portfolio CLI

Everything here is offline. Do not run `push`, `sync` without `--dry-run`,
`publish-datasets --apply` or any other command that talks to Kaggle to check a change.

There is nothing to install into the repo: the package runs from `PYTHONPATH`.
The dataset builders need numpy and pandas, so run them in the same throwaway
environment `scripts/verify` uses:

```sh
uv run --no-project --python 3.11 --with numpy --with pandas --with scikit-learn \
  --with requests --with pyyaml --with "kaggle<2" bash manage.sh build-datasets
./manage.sh validate | tail -2
./manage.sh digest
./manage.sh help | head -5
```

Expected:

- `build-datasets` prints one line per dataset and exits 0. The CSVs are gitignored.
- `validate` ends with `Checked 67 files — 0 error(s)` (the count grows with the
  repo). On a fresh clone it fails with `resource path ... not found` until
  `build-datasets` has run.
- `digest` prints a `Grandmaster digest` message built from `medal_ops/history/`.
- `help` starts with `Usage: ./manage.sh <command> [options]`.

For the full gate run `./scripts/verify` (about 4 minutes): guardrails, ruff,
dataset build, preflight, pytest with coverage and the script smoke tests.

Nothing stays running, so there is nothing to stop.
