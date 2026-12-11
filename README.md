# Does Jev use confidence to drive abstention?

Code and data for a replication of Phases 1 and 2 of

Kumaran et al. (2026). Causal Evidence that Language Models use Confidence to Drive Behavior.
*Nature Machine Intelligence*. https://doi.org/10.1038/s42256-026-01293-x

run on TypeSafe's Jev (`jev-1.13.0`) instead of a text-generating LLM. Jev returns a probability
for every option of a multiple-choice question, so confidence is read directly from its output.
Phases 3 and 4 of the paper are not included (steering needs model internals, which the API does
not expose).

The items are the paper's own 1000 main and 1000 calibration questions, taken from their OSF
repository (https://osf.io/resw4) with their option order. Hypotheses and variable definitions
were written down before the abstention data was looked at, see `PREREGISTRATION.md`.

Results are in [`results/REPORT.md`](results/REPORT.md).

### Requirements

Python 3.13 and the packages in `requirements.txt`.

    python3 -m venv .venv
    .venv/bin/pip install -r requirements.txt

### Rebuilding the results

Every request sent to Jev and every response is saved in `results/raw_responses/`. The tables,
figures and report can be rebuilt from these without an API key:

    .venv/bin/python -m jevconf preflight-report
    .venv/bin/python -m jevconf pilot-report
    .venv/bin/python -m jevconf analyze

`python -m jevconf html` also writes the report as a single HTML file with the figures inside
(`results/report.html`, not committed), which is handy for sending it to someone.

### Collecting the data again

This needs a TypeSafe API key in `TYPESAFE_API_KEY` or in `.env` (see `.env.example`). Requests
already in `results/raw_responses/` are skipped, so runs can be interrupted and resumed.

    .venv/bin/python -m jevconf preflight
    .venv/bin/python -m jevconf phase1-calib
    .venv/bin/python -m jevconf phase1-main --reps 5
    .venv/bin/python -m jevconf pilot
    .venv/bin/python -m jevconf noul --reps 5
    .venv/bin/python -m jevconf difficulty
    .venv/bin/python -m jevconf phase2 v1_commit --reps 5
    .venv/bin/python -m jevconf phase2 v2_paper

It is about 37k requests (under $1 and roughly ten minutes in September 2026). Jev is not fully
deterministic, so a new run will differ slightly from the saved one.

### Contents

`jevconf/` has the code: request templates (`prompts.py`), item sets (`dataset.py`), the API
client (`client.py`), data collection (`runners.py`) and the analysis (`metrics.py`,
`analysis.py`, `html_report.py`). `data/osf_kumaran/` is a copy of the paper's OSF materials.
`results/tables/master_v1_commit.csv` has one row per item with every variable used in the
analysis.

### License

Code is MIT. The files in `data/osf_kumaran/` are from Kumaran et al. (data CC-BY-4.0, code MIT);
please cite their paper if you use them.
