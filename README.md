# Kaggle

The notebooks, datasets and competition entries behind [kaggle.com/lorenzoscaturchio](https://www.kaggle.com/lorenzoscaturchio), and the small tested package that publishes them.

[![CI](https://github.com/gr8monk3ys/kaggle/actions/workflows/ci.yml/badge.svg)](https://github.com/gr8monk3ys/kaggle/actions/workflows/ci.yml)

![Stacked area chart of US Federal Register documents published each month from January 2024 to October 2026, with two deep drops in early and late 2025](datasets/federal-register/cover.png)

*Every document in the US Federal Register for 34 months. The two holes are the January 2025 regulatory freeze and the October 2025 shutdown. [The dataset](datasets/federal-register).*

## Start here

[**5 Ways Your Cross-Validation Lies to You**](https://www.kaggle.com/code/lorenzoscaturchio/5-ways-your-cross-validation-lies-to-you) builds five leaks on purpose. Four of them use random numbers, where an honest score has to be about 0.5:

| The leak | Fake score | Honest score |
|---|---|---|
| Selecting features on the full dataset | 0.730 | 0.517 |
| Target encoding without out-of-fold | 0.841 | 0.507 |
| Random folds on grouped rows | 1.000 | 0.500 |
| Duplicate rows split across folds | 0.756 | 0.555 |
| Shuffled folds on a time series (R²) | 0.987 | -0.625 |

**Real data.** Two datasets come from public APIs and are committed here, because the moment can't be fetched again:

- [US Federal Register, 2024 to 2026](https://www.kaggle.com/datasets/lorenzoscaturchio/us-federal-register-documents-2024-2026): 76,223 rules, proposed rules, notices and presidential documents
- [GitHub ML and AI repositories](https://www.kaggle.com/datasets/lorenzoscaturchio/github-ml-ai-repositories-2026): 7,636 repositories with 500 stars or more, across 20 topics

**Generated data.** The other eleven datasets come from seeded scripts, so they rebuild byte for byte and their CSVs aren't committed. The synthetic ones say so in their README. Use them to learn a method, never to learn about the world.

[Where things stand](docs/reports/grandmaster-tracker.md), with the gap to each next tier. Nothing here votes, follows or posts by itself. [An earlier version did](docs/adr/0007-no-automated-engagement.md), and it earned about one vote a notebook.

## What's in the repo

| Path | What lives there |
|---|---|
| [`projects/educational/`](projects/educational) | 28 teaching notebooks, one per folder |
| [`projects/competitions/`](projects/competitions) | one folder per competition entry |
| [`datasets/`](datasets) | 13 datasets: metadata, README, `explore.ipynb`, and the script that makes the data |
| [`kaggle_portfolio/`](kaggle_portfolio) | the package behind `./manage.sh` |
| [`docs/reports/`](docs/reports) | the tracker, and the competition scout's report |
| [`docs/adr/`](docs/adr) | decisions |
| `medal_ops/history/` | snapshots `sync` records, so `digest` can show change over time |

The `.ipynb` files are the source for every notebook. Edit them directly, and run them on Kaggle before publishing a claim about results.

## Setup

Linux, macOS or WSL with Python 3.11:

```bash
git clone https://github.com/gr8monk3ys/kaggle.git && cd kaggle
python3 -m venv .venv && . .venv/bin/activate
pip install pytest pytest-cov pytest-mock requests pyyaml numpy pandas scikit-learn "kaggle<2"
./manage.sh build-datasets      # dataset CSVs are generated, not committed
python -m pytest -q             # offline: Kaggle is an in-memory fake
```

For anything that talks to Kaggle, create a token at [kaggle.com/settings](https://www.kaggle.com/settings) (API, *Create New Token*), save it as `~/.kaggle/kaggle.json`, and `chmod 600` it. Never commit it.

## Commands

`./manage.sh help` lists everything. These need no account:

```bash
./manage.sh validate                 # metadata, declared files present, no credentials
./manage.sh dataset-usability        # scores each dataset against Kaggle's checklist
./manage.sh preflight --no-pytest    # the CI gate, without the tests
```

A dataset is never published without the files its metadata declares. The Kaggle client refuses an incomplete folder whichever command asks.

<details>
<summary>Publishing, competing and tracking</summary>

**Publish**

| Command | Does |
|---------|------|
| `validate [dir]` | Checks metadata (required fields, title and keyword limits, declared files present, no credentials) |
| `push <dir>` | Validates, then publishes one notebook or dataset |
| `push-nb` / `push-ds` / `push-all` | The same for every notebook, every dataset, or both |
| `build-datasets [name ...]` | Regenerates dataset CSVs from each seeded `create_dataset.py` |
| `publish-datasets [--apply]` | Publishes datasets that pass the usability gate (dry run without `--apply`) |
| `dataset-usability` | Scores each dataset against Kaggle's usability checklist |

**Compete**

| Command | Does |
|---------|------|
| `scout [--update]` | Ranks live boards twice: for competition medals (Featured and Research only) and for notebook votes (any active board) |
| `create-competition-entry <slug>` | Scaffolds a starter notebook and metadata for a competition; files that already exist are left alone |
| `competition-lab <slug>` | Runs a local cross-validated benchmark and can write or submit a submission |
| `leaderboard record\|report` | Records your rank on entered competitions over time |
| `link-competition <dir> <slug>` | Attaches a notebook to a competition and republishes it |

**Progress**

| Command | Does |
|---------|------|
| `sync [--dry-run]` | Pulls live notebook, dataset and competition counts into the tracker and records a snapshot |
| `digest` | One-message summary of change since the last snapshot |
| `doctor` | Checks the tracker parses, how stale it is, and whether Kaggle accepts the credentials |
| `auth-doctor` | Checks the key, dataset ownership and upload authorisation (exit 3 means Kaggle rejected the key) |
| `status` / `votes` | Live notebook and dataset listing, with distance to each medal |
| `preflight` | The CI gate: validate, doctor, dataset usability, tests |

The two real datasets refresh with their own `fetch_dataset.py`. The GitHub one needs `gh auth login`; the Federal Register needs no key.

</details>

<details>
<summary>What runs on GitHub</summary>

| Workflow | When | What |
|----------|------|------|
| [`ci.yml`](./.github/workflows/ci.yml) | Every pull request, and pushes to `main` | Builds the datasets, runs `preflight --no-pytest`, the test suite with coverage, and smoke runs |
| [`medal-ops-health.yml`](./.github/workflows/medal-ops-health.yml) | Weekly | Doctor, dataset usability and a dry-run sync; opens an issue on failure and closes it on recovery |
| [`telemetry.yml`](./.github/workflows/telemetry.yml) | Weekly | Live sync and scout refresh, proposed as a PR |
| [`live-smoke.yml`](./.github/workflows/live-smoke.yml) | Manual | Authenticated, non-mutating publish checks |
| `security-baseline.yml`, `semgrep.yml` | Scheduled | Security scans |

The scheduled jobs need a `KAGGLE_API_TOKEN` (or `KAGGLE_USERNAME` + `KAGGLE_KEY`) repository secret. If Kaggle rejects the key, they warn and run offline instead of failing; rotate the secret to restore live data.

</details>

## License

[MIT](./LICENSE) for the code. Each dataset has its own licence, in its `dataset-metadata.json`.
