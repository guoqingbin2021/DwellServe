# Reproduction notes

## Decision service

The archived run used Docker in a single emulated Linux guest. The 16 partitions split jobs by seed modulo 16. They receive gap and ledger observations without outcome labels. One coordinator collects the answers over an isolated bridge. The default verifier reconstructs decisions locally and compares the stored action vectors after decompression. The records also include hashes of the host runs that consumed the Docker answers. The host simulator checked every returned bit against its computed choice before applying it. Each receipt covers the Retire summary and ordered exit pairs.

For a separate Docker Compose replay on an isolated local project, run from the repository root

```sh
docker compose -p dwellserve-replay -f mesh/compose.yaml up --build --exit-code-from coordinator
docker compose -p dwellserve-replay -f mesh/compose.yaml down
```

This portable Compose configuration is an alternative launcher for the recorded worker and coordinator code. The original run used a guest-specific supervisor. No host ports or Docker socket are mounted in the containers. The build needs the Python base image. The coordinator prints 16 shard hashes, 350 decision lines, two snapshots and a completion marker. The workers wait for the coordinator. The project stops when it exits. The host-specific supervisor markers in the archived log are absent in Compose. Logs are decision checks, never throughput measurements.

## Devices

CPU checks need neither GPU packages nor model weights. The probes expect local Qwen3-8B weights whose file hashes match `device/duo.json`. Use a separate CUDA environment with PyTorch 2.5.1+cu121, Transformers 4.53.3, Accelerate and safetensors. The reference device is an NVIDIA A40 with BF16 and SDPA. The one-slot program checks for more than 30 GB free. The two-process probe uses two distinct GPUs. Supply empty output paths and keep the protocol and code bytes unchanged. From the root, replace the example weights directory with the local model path.

```sh
python -B device/slot.py --gpu 0 --weights /models/Qwen3-8B --out local-slot.jsonl
python -B device/duo.py --cards 0 1 --weights /models/Qwen3-8B --out local-pair
```

The slot code overwrites an old reservation after synchronization. It times preparation before a synthetic local socket disconnect and then times the next token. The slot quota covers one standby. The reference, weights, additional tensors and recovery work are outside that quota. The caller supplies adequate lead time and chooses the second session for the failure. The 294.52 ms delay check is arithmetic on synchronized measurements.

The L20 transfer records are prior measurements from a separate two-host test. The code bundle does not provision machines or reproduce that network. Transport, numerical continuity, ledger decisions and system-level outcomes have distinct evidence.

## Input sources

The paper describes the preprocessing and the service model. Upstream datasets include [ACN-Data](https://ev.caltech.edu/dataset), [Palo Alto charging sessions](https://data.cityofpaloalto.org/dataviews/257812/electric-vehicle-charging-station-usage-july-2011-dec-2020/), [SWE-agent trajectories](https://huggingface.co/datasets/nebius/SWE-agent-trajectories) and [SWE-smith trajectories](https://huggingface.co/datasets/SWE-bench/SWE-smith-trajectories). A connection interval is a proxy for worker availability. It provides no measurement of GPU capability. The language-model workloads use token counts and simulated tool intervals. The GPU probes use synthetic tokens.

