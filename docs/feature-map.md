# Feature map

Everything a user can reach through `./manage.sh`, in the user's words. Every
row below needs no Kaggle credentials and no network. The dataset CSVs are not
committed, so run `./manage.sh build-datasets` first: `validate`,
`dataset-usability` and `preflight` exit 1 on a clean checkout without them.

Commands that need a Kaggle token (`status`, `votes`, `push*`, `sync`,
`scout`, `leaderboard`, `publish-datasets`, `auth-doctor`, `smoke-live`,
`usability-tracker`, `link-competition`, `create-competition-entry`,
`competition-lab`) are not in this table: they cannot be checked offline, and
a row that was not reached is not a row. Check them with `./manage.sh auth-doctor`
first, then run the command itself.

| Feature | Where | How to reach it | How to check it works |
|---|---|---|---|
| See every command | `manage.sh` | `./manage.sh help` | Prints the command list, exit 0 |
| Rebuild the dataset CSVs | `datasets/*/create_dataset.py` | `./manage.sh build-datasets` (or name one dataset) | Each dataset prints `Built <name>`; the CSVs appear in its folder and are not committed |
| Check my notebook and dataset metadata is publishable | `kernel-metadata.json`, `dataset-metadata.json` under `projects/` and `datasets/` | `./manage.sh validate` (or `validate <dir>`) | After `build-datasets`, ends with `All metadata files valid.` and exit 0; a broken file prints its error and exits 1 |
| Score each dataset against Kaggle's usability checklist | `datasets/` | `./manage.sh dataset-usability` (after `build-datasets`) | Last line is `Summary: N datasets, average X, 0 below gate 70`; reports land in `medal_ops/reports/` |
| Check the repo is healthy before I push | whole repo | `./manage.sh preflight --no-pytest` (drop the flag to include the tests; after `build-datasets`) | Ends with `Repo ops passed.` and exit 0 |
| See what changed since the last snapshot | `medal_ops/history/` | `./manage.sh digest` | Prints `Since last snapshot`, `Nearest deadline` and `Top action today` |
| Check the progress tracker still parses and how stale it is | `docs/reports/grandmaster-tracker.md` | `./manage.sh doctor` | Prints `Summary: 0 error(s)`; the Kaggle-credential warning is expected offline |
| Run the same gate CI runs | `scripts/verify.sh` | `make verify` | Ends with `verify: all checks passed` |
