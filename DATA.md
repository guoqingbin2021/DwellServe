# Evidence and reuse

## Task lengths

The frozen replay uses [SWE-rebench leaderboard trajectories by Nebius](https://huggingface.co/datasets/nebius/SWE-rebench-leaderboard-trajectories), Python spring 2026 split, dataset revision recorded as ed7fa382d5a6bbdd1524a0fde184f76fc88982e8. The dataset card specifies [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). This release transforms selected messages, tool results and assistant actions into lengths using the Qwen3-8B tokenizer, then replays capped turns with modeled resets and tool delays. It contains no original message text. The 24 selected row offsets, issue digests, path digests and original trajectory checksums are in [data.json](runtime/project/final_study/submission27/freeze27/data.json). The original acquisition script used the dataset viewer. A future viewer request can change if the upstream branch advances. Use the stored lengths and checksums for reproducibility.

An early contiguous sample contained only two issues and was discarded before policy evaluation. The replay uses the fixed equally spaced sample, with no filtering by model outcomes. Tasks repeat across days and policies. The 37-date paired intervals are conditional on this bank. The two previous development banks are archived separately.

## Worker availability

[ACN-Data](https://ev.caltech.edu/dataset) and the [archived ACN exports](https://github.com/krishna2prakash/ev-charging-optimization/tree/3cfce697d6ed82b6e48987bc3202050e82d5bf4e/data/raw) supply JPL and Caltech visits. The [City of Palo Alto records](https://data.cityofpaloalto.org/dataviews/257812/electric-vehicle-charging-station-usage-july-2011-dec-2020/) supply the third site. These are proxies for worker presence. No data are available about the GPU or the exact notification process from these connections.

The processed panel replaces visitor keys with within-day indices and supplies the historical profiles and forecast values needed by the policy. No cross-date join on a visitor key is required. Source dates and times can remain distinctive. Do not attempt reidentification. Original datasets remain subject to the respective suppliers' terms. Before posting the processed data publicly, confirm redistribution rights for each upstream source, including historical records in the legacy archive. No blanket license is supplied for upstream materials.

## Local device measurements

The [Qwen3-8B weights](https://huggingface.co/Qwen/Qwen3-8B) are external. The release contains device timing and comparison records. The first 18 local A40 pairs are in evidence/device. The packaged wrapper was rerun with device indices 1 and 2 under PyTorch 2.5.1+cu121 and safetensors 0.6.2. The additional 18 matches and timings are saved separately in evidence/device_reproduction. They are a reproducibility check, not additional cells in the primary hardware experiment.

## Interpreting the diagnostics

The loss breakdown separates timely events first. A late call whose initial wait and notification already exhaust the one-second budget is in no_slack. Among remaining late calls, unconfirmed means no confirmed prefix at loss. It does not imply that nothing was in flight or that preparing a prefix would have been sufficient.

For each session with a window miss, first_solo counts first late calls whose modeled isolated prefill exceeds one second. Of the remainder, first_admit counts cases in which the initial admission wait plus modeled isolated prefill exceeds one second. first_fault counts cases associated with a loss after those two checks. These ordered descriptive categories do not establish causal effects. A complete set of recorded reasons remains available in the per-arm why object.
