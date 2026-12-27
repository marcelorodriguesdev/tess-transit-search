# TESS transit search

[![Binder](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/marcelorodriguesdev/tess-transit-search/HEAD)

An independent, reproducible search for transit-like signals in TESS SPOC light
curves of 20 stars. Every detection is compared with the TESS Objects of Interest
(TOI) list and with the TESS threshold-crossing events (TCEs). Detections without a
match go through a vetting checklist.

Site: <https://marcelorodriguesdev.github.io/tess-transit-search/>

![Depth and period of every detection, by catalog status](results/detections.png)

## Results

Run of December 27, 2026, with the TOI table last modified on December 24, 2026:

| Quantity | Value |
|---|---|
| Stars searched | 20 |
| Detections | 22, in 17 stars |
| Match a known TOI | 17 |
| Match a known TCE | 2 |
| New (no catalog match) | 3 |
| New, requires follow-up | 2 |
| New, rejected by checks | 1 |

The search recovered 17 of the 20 TOIs without using their ephemerides. TOI-2425.01
was found at one fifth of its 50.69-day period. Three TOIs were missed:

- TOI-649.01 and TOI-5457.01 have an SNR above 10, but their SDE is about 5, below the
  limit of 7. The limit was set before the search and was not changed afterwards.
- TOI-4322.01 has a period of 13.42 days, outside the searched range.

**The three new signals look like stellar variability, not transits.** All have
periods below 1 day, dips that last about a third of the period, and a brighter star at
the opposite phase. Two of them keep the status "requires follow-up" only because their
stars lack a radius or mass, so the duration check is not available.

![Recovered fraction of injected transits, by period and depth](results/completeness.png)

At least half of the injected transits deeper than 400 ppm were recovered for periods
below 4 days. For periods of 4 to 13 days the limit is 1600 ppm. Recovery differs
strongly between stars and is zero for four of them.

## What this project does and does not claim

- It reports periodic dips that pass fixed thresholds.
- It does **not** claim a discovery. A new detection is a candidate that needs
  follow-up, and most detections are expected to be known signals or false positives.
- "Requires follow-up" means only that no check failed.
- It is independent work. Nothing is submitted to Planet Hunters TESS or Zooniverse.

## Run from scratch

Requirements: Python 3.12 and, for the site, [Quarto](https://quarto.org).

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m src.run_all
```

The last command runs every step: downloads, search, cross-match, vetting and
injection-recovery. It needs about 1 GB of disk space. MAST can take a long time to
answer. Each access has a time limit and is retried a few times. If the archive still
fails, the command stops with the error. Run it again and it continues from the files
already saved.

| Option | Effect |
|---|---|
| `--reselect-targets` | Rebuild `config/targets.csv` with the seeded rule |
| `--skip-injections` | Keep the previous completeness results |
| `--incremental` | Search only the stars with new SPOC sectors |

Files in `data/raw/` are never modified. A full run uses the newest saved copy of the
TOI table and of the TCE index. Delete `data/raw/` to use the current catalogs.

Build the site and run the checks:

```bash
QUARTO_PYTHON="$PWD/.venv/bin/python" quarto render site
```

```bash
.venv/bin/ruff check . && .venv/bin/ruff format --check . && .venv/bin/pytest
```

The tests do not use the network.

## Repository

| Path | Content |
|---|---|
| `config/search.yml` | Every analysis constant |
| `config/targets.csv` | Target list |
| `src/` | Pipeline |
| `results/` | Detections, vetting, completeness and figures |
| `references/` | Reference list and access log |
| `site/` | Quarto site |
| `notebooks/exploration.ipynb` | Interactive look at the results |

## Limitations

- The targets are stars that already host a TOI. Detection rates do not describe
  field stars.
- The target list excludes stars with more than 5 SPOC sectors, to bound the
  computing time.
- The search covers periods from 0.5 to 13 days. Longer periods can appear only as a
  fraction of the true period.
- The SDE threshold rejects some real signals with a high SNR, mainly at short
  periods and with long gaps between sectors. See the missed TOIs in the results.
- With long gaps, the detected period can be an alias of the true period.
- The checks do not use pixel data, so they cannot exclude contamination by nearby
  stars. The secondary check examines only phase 0.5.
- Completeness comes from 20 injections per cell, so its intervals are wide.

## Sources

- TOI table: [ExoFOP](https://exofop.ipac.caltech.edu/tess/)
- Light curves and TCE statistics: [MAST](https://archive.stsci.edu/missions-and-data/tess)
- Full list with access dates: [references/references.md](references/references.md)
- Every access: [references/access_log.csv](references/access_log.csv)

The code has an MIT license. The data keep the mission's license and data policy. MAST
states that most of its data are in the public domain under CC0 and asks for an
acknowledgement ([data use policy](https://archive.stsci.edu/publishing/data-use)).
The acknowledgement texts are in the reference list.

## How to cite

Use [CITATION.cff](CITATION.cff).

## Publication

`publish.yml` starts on every push to `main`. It runs the checks and then waits for
approval in the `publication` environment. Nothing is published before the reviewer
approves. In a fork, add the reviewer before the first push, and create the `gh-pages`
branch once with `quarto publish gh-pages site`, as the
[Quarto guide](https://quarto.org/docs/publishing/github-pages.html) describes.

### Automatic updates (prepared, not active)

`.github/workflows/update.yml` runs only by hand. Its weekly schedule is commented
out. The job `analyze` searches the stars with new sectors and opens a pull request.
It uses a reduced grid (`TESS_SEARCH_PROFILE=ci`). The column `search_profile` marks
those rows. The job `publish` waits for approval and stops if the pull request is
not merged.

Do these steps by hand before the first run:

1. Settings > Environments > `publication` > Required reviewers: add the repository
   owner.
2. Settings > Branches: add a rule on `main` that requires 1 approved pull request
   before merge.
3. Settings > Notifications: choose to receive workflow emails only on failure, if
   preferred.
4. Settings > Actions > General > Workflow permissions: enable "Allow GitHub Actions
   to create and approve pull requests". Without it, `analyze` cannot open the pull
   request.

**Order of approval:** merge the pull request first, then approve `publish`.

A merge is a push to `main`, so it starts `publish.yml` too. Two approvals then wait.
Approve one and reject the other, because both publish the same `main`.

The workflows use only the default `GITHUB_TOKEN`.
