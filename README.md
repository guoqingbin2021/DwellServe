# DwellServe

## When does reclaiming a standby prefix help another session recover?

This repository contains the decision code, recorded controller inputs, paired measurements and analysis for a study of revocable inference workers. It runs offline on CPU once the Python dependencies are installed. The numerical GPU probes are optional. No cloud account is used.

### Reproduce the analysis

Use Python 3.12 in a fresh environment. The reference environment used 3.12.4, NumPy 1.26.4 and Matplotlib 3.8.4. From the extracted repository root run

```sh
python -m pip install -r requirements.txt
python -B verify.py
python -B example.py
python -B analysis/figures.py
```

Keep assertions enabled. The verifier checks the release manifest and reconstructs the published summaries in a temporary directory. It checks 350 five-arm jobs, 10,875 per-arm exit records, 532,286 observed gap decisions, 13,135 exchange decisions, uncertainty estimates and device logs. It does not resubmit experiments. The example prints the paired JPL intervention with a deficit of 1,947 positions. The plots are written as PDF and PNG files under `analysis/`.

Run `python -B analysis/budget.py` and `python -B analysis/confirm.py` **in a working copy** to rewrite the measured cost, mixture, validation and interval CSVs. Rewriting can change file checksums across platforms. Restore the original copies before rechecking the release manifest. The verifier tolerates rounding differences in recomputed numeric fields.

### What the evidence says

The frozen comparisons increase mean timely recovery per disruptive departure by 1.65 and 0.92 percentage points. Both date-clustered simultaneous intervals include zero. Protection and recovery consume more compute and traffic. Two loss records in the earlier development workloads pass the strict local shortfall and dual-intervention tests. These cases show how reuse can matter. They do not estimate its average causal contribution.

| Paper result | Files | How to check |
| --- | --- | --- |
| Placement and memory sweep | `evidence/dev_main.csv`, `resource_jobs.csv`, `resources.csv` under evidence | Inspect the original panel and fixed subgrid. |
| Retirement and progressive updates | `analysis/controller.py`, `kernels/`, `research/coverage_lab/reuse/solve.py` | Boundary and allocation checks in the verifier. |
| Stress workloads H1 and H2 | `evidence/full_jobs.csv`, `full_paired.csv`, `interaction.csv`, `all_comparisons.csv` | Development comparisons only. |
| Which release mattered | `evidence/attribution.csv`, `counts.csv`, `direct_veto.csv` | Run the example and verifier. |
| Exact on-demand exchange | `analysis/exchange_rule.py`, `analysis/check_exchange.py`, `exchange/` | Enumerate the recorded candidate sets and 2,000 small seeded instances. |
| Measured mask points and cost-matched projections | `analysis/cost_jobs.csv`, `budget.py` | The projection mixes adjacent masks under full Keep cost. |
| Frozen tasks and dates | `analysis/validation_jobs.csv`, `exits.csv`, `confirm.py`, `protocol/` | The six date contrasts form one family. Seven-day clustering is a sensitivity check. |
| Container check | `mesh/`, `evidence/actions.json`, `mesh.txt`, `receipts.json` | Compare decompressed decisions, input digests, ordered exits and response digests. |
| Devices | `device/`, `evidence/a40_original.csv`, `two_host.csv` | Saved observations are checked without a GPU. |

### Scope

This is a reproducible **decision replay and reanalysis**. It includes portable scheduling kernels, the exact deficit solver, controller network services, two executable GPU probes and the code used for the original policy interventions. The files in `research/` document integration with the parent simulation project. They rely on its original layout, calibrated engine, traces, forecast model, loaders and dependencies. They cannot regenerate the complete pool workload from a clean checkout. Replaying recorded observations checks the executed policy. A changed policy would alter later observations and require a fresh simulation.

The data consist of counts, timings, scalar features, local numeric indices, site-day labels, seeds and fingerprints. Raw visits, prompts, access credentials, cloud inventory and model weights are excluded. The canonical code and plan digests refer to the original run. The parent loader audit was reduced to the dates and counts needed to check separation. The initial weekday filter rejected weekend jobs before scoring. The amendment restored the 87 registered weekend jobs and kept every eligible weekday. The experiment was internally frozen, without an external preregistration service.

See [reproduction notes](REPRODUCTION.md) for the Docker and GPU commands and [data dictionary](DATA.md) for metric definitions. There is no publication or redistribution license granted by this snapshot. Respect the terms of the original data and model providers.

