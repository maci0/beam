<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/logo-dark.svg">
    <img src="docs/logo-light.svg" alt="beam" width="380">
  </picture>
</p>

<p align="center">
  <b>A drop-in alternative to <a href="https://ray.io">Ray</a>, scoped to one job:<br>making vLLM distributed inference work across nodes.</b>
</p>

<p align="center">
  <a href="https://github.com/maci0/beam/actions/workflows/ci.yml"><img src="https://github.com/maci0/beam/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <img src="https://img.shields.io/badge/coverage-100%25-brightgreen" alt="coverage">
  <img src="https://img.shields.io/badge/tests-742-brightgreen" alt="tests">
  <img src="https://img.shields.io/badge/ty-type%20checked-blue" alt="Type checked by ty">
  <img src="https://img.shields.io/badge/python-3.9%2B-blue" alt="python 3.9+">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-AGPL--3.0-blue" alt="license AGPL-3.0"></a>
</p>

It implements only the slice of Ray that vLLM's `RayDistributedExecutor` uses:
cluster membership, GPU accounting, placement groups, and an actor-call hub.
The heavy tensor-parallel traffic still goes over NCCL/torch.distributed, exactly
as with real Ray, so beam stays small. Pure Python, no build step, one dependency.
([vLLM parallelism & scaling](https://docs.vllm.ai/en/latest/serving/parallelism_scaling/).)

**4,063 lines, 162 KB, 1 dependency** vs Ray's 644k Python LoC / 183 MB install
(see [docs/DESIGN.md](docs/DESIGN.md#size-vs-ray)).

## Documentation

- [CONTRIBUTING.md](CONTRIBUTING.md): setup, the `make` targets, before you open a PR
- [docs/DESIGN.md](docs/DESIGN.md): rationale and scope (why it's this small, the contract)
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): components, topology, end-to-end startup walkthrough
- [docs/PROTOCOL.md](docs/PROTOCOL.md): wire format and every message type
- [docs/API.md](docs/API.md): the full ray surface implemented, mapped to daemon ops
- [docs/OPERATIONS.md](docs/OPERATIONS.md): multi-node deploy, NCCL/RoCE, memory, troubleshooting
- [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md): file map, tests, keeping the shim in sync with vLLM
- [docs/THREAT_MODEL.md](docs/THREAT_MODEL.md): attack surface, trust boundaries, threats, and the controls that exist
- [SECURITY.md](SECURITY.md): what to check before deploying, supported versions, reporting a vulnerability
- [test/dgx/README.md](test/dgx/README.md): the two-node DGX Spark harness
- [CHANGELOG.md](CHANGELOG.md): what changed in each release, and what breaks on upgrade
- [docs/RELEASING.md](docs/RELEASING.md): versioning, tags, and how a release is cut

## Deploy into the stock vllm-openai image (no rebuild)

The `vllm/vllm-openai` image no longer ships ray, so nothing shadows the shim,
and beam runs on the image's own python. Inject it with **one read-only bind
mount**; `PYTHONPATH` points python at the shim, and beam writes a `ray` launcher
itself on first start.

    mkdir -p /opt/beam
    cp -r python examples /opt/beam/      # /opt/beam/{python,examples}
    # or grab the bundle from a release:
    #   curl -sL https://github.com/maci0/beam/releases/latest/download/beam-bindmount-<tag>.tar.gz | tar xz -C /opt/beam --strip-components=0

    # head node (stock image, one mount, image python as entrypoint)
    docker run -d --name beam-head --network host --gpus all --ipc host \
        -v /opt/beam:/opt/beam:ro -e PYTHONPATH=/opt/beam/python \
        --entrypoint python3 vllm/vllm-openai:latest \
        -m ray start --head --port 6379 --block

    # each worker node
    docker run -d --name beam-worker --network host --gpus all --ipc host \
        -v /opt/beam:/opt/beam:ro -e PYTHONPATH=/opt/beam/python \
        --entrypoint python3 vllm/vllm-openai:latest \
        -m ray start --address <HEAD_IP>:6379 --block

    docker exec beam-head python3 -m ray status

    # serve, pointing vLLM at the ray backend (runs in the head container)
    docker exec beam-head vllm serve <model> \
        --tensor-parallel-size 2 \
        --distributed-executor-backend ray

    # then hit it
    docker exec beam-head curl -s localhost:8000/v1/completions \
        -H 'Content-Type: application/json' \
        -d '{"model":"<model>","prompt":"The capital of France is","max_tokens":8}'

vLLM's `import ray`, placement-group creation, and per-worker RPCs are served by
beam. GPUs are detected from `/dev/nvidia*`; override with `--num-gpus N` or
`BEAM_NUM_GPUS` (DGX Spark / GB10 needs the override, its device nodes are not
`/dev/nvidia*`).

beam implements vLLM's MessageQueue ray executor, not Ray Compiled Graph.
Recent vLLM selects that executor by default; only **older vLLM** versions need
it forced with `-e VLLM_USE_RAY_V2_EXECUTOR_BACKEND=1`.

`test/dgx/` is a ready-made harness for two DGX Spark nodes (deploy, up,
control-plane test, vllm-test) and is verified end-to-end on real GB10 nodes. See
`test/dgx/README.md`.

### Bare metal (no container)

    uv pip install ./python       # provides `import ray` and the `ray` command
    ray start --head --port 6379          # head, blocks
    ray start --address <HEAD_IP>:6379    # each worker
    ray status                            # nodes/GPUs; exit 1 if any node is DOWN
    ray stop                              # stop the local daemon, clean its runtime files

Uninstall a real ray from the environment first (`uv pip uninstall ray`): both
distributions are named `ray` and write the same `ray/` package, so installing
one over the other leaves a mix of both.

`ray --help` (and `--help` on any command) exits 0 and prints to stdout; exit 1
means a runtime error (no daemon, node down), exit 2 a usage error.

## Verify without GPUs

Everything below needs only [`uv`](https://docs.astral.sh/uv/); no GPU, no
torch, no venv setup. `make` lists the targets, `make check` runs everything
CI runs (the tool versions are pinned in the `Makefile`; the harnesses install
cloudpickle from `requirements.lock`, the hash-pinned export of `uv.lock`):

    make check                     # lint + types + shellcheck + unit/fuzz + import + e2e
    make test                      # unit + fuzz suite only, ~10s
    make e2e                       # the four control-plane harnesses below

Each harness also runs standalone (fake GPUs via `BEAM_NUM_GPUS`):

    bash test/run_e2e.sh          # single head, 4 fake GPUs
    bash test/run_multinode.sh    # GPU-less head + a 4-GPU worker, routed through the hub
    bash test/run_edge.sh         # error propagation, wait, parallelism, leak-fix
    bash test/run_driver_on_worker.sh  # driver on a worker node

See [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md) for the file map, the lint/type
setup, and how to keep the shim in sync with vLLM.

## Validated topologies

Each row ran end to end on real hardware (or fake-GPU control plane where noted).
The data plane is NCCL/RCCL on GPU backends, or gloo (torch.distributed) on the
CPU/Vulkan backend; beam carries only the control plane either way.

| topology | hardware | result | harness |
|---|---|---|---|
| Single node, TP=1 | 1× GB10 (NVIDIA DGX Spark) | inference ✓ | `test/dgx/dgx.sh` |
| 2 nodes, TP=2 | 2× DGX Spark, NCCL over **RoCE + TCP** | inference ✓ | `test/dgx/dgx.sh` |
| **CPU head + 2 GPU workers**, TP=2 | AMD CPU head (0 GPU, no vLLM) + 2 NVIDIA sparks over RoCE | inference ✓, head is pure control plane on a *different arch*; driver runs on a worker | `test/run_cpuhead_gpuworkers.sh` |
| 3-node CPU control plane | 3 machines (AMD + 2 NVIDIA), fake GPUs | 1 actor/node, cross-node placement ✓ | `test/run_cpu_cluster.sh` (N=3) |
| 4-node CPU control plane | 4 machines, fake GPUs | 1 actor/node, cross-node placement ✓ | `test/run_cpu_cluster.sh` |
| Single node AMD ROCm, TP=1 | RX 7900 XTX, vLLM 0.23 | inference ✓ | `test/run_rocm.sh` |
| Cross-node AMD control plane | 2 AMD nodes | placement + RCCL **init** on both ranks ✓ | `test/run_rocm_2node.sh` |
| **2 nodes, TP=2, Vulkan over gloo** | RX 7900 XTX (gfx1100) + RX 6900 XT (gfx1030), heterogeneous, vllm-vulkan, all-reduce over **gloo/TCP** | inference ✓ (correct output, full data plane closed) | manual 2-node vllm-vulkan |
| **2 nodes, TP=2, cross-arch + cross-vendor** | **x86_64 AMD RX 6900 XT (RDNA2)** + **aarch64 NVIDIA GB10 (Blackwell)**, vllm-vulkan, all-reduce over **gloo/TCP** | inference ✓ (correct output) | manual 2-node vllm-vulkan |

CPU-only rows fake the GPU count (`BEAM_NUM_GPUS`) to exercise membership,
placement, and actor RPC without devices.

The **Vulkan-over-gloo** rows close the full cross-node data plane end to end
(MessageQueue broadcast/response over zmq **and** the tensor-parallel all-reduce
over gloo). The last row does it across **two CPU architectures and two GPU
vendors at once**: half the model sharded onto an x86 AMD RDNA2 card, half onto
an aarch64 NVIDIA Blackwell GPU, each computing on Vulkan, reducing over gloo;
beam ships the same actor bytecode to both (same Python minor version) and the
node-agnostic control plane does not care about arch or vendor. Cross-node
**RCCL** *completion*
specifically is the remaining open item: blocked every time by hardware/cloud
availability (homogeneous 2-node NVIDIA/AMD with a real RDMA network), never by
beam. Harnesses for it are ready: `test/run_rocm_cluster.sh` (SSH-into-node) and
`test/run_rocm_azure.sh` (VM + docker).

Three gotchas surfaced closing the gloo row, all worth knowing for any multi-node
deploy (see [docs/OPERATIONS.md](docs/OPERATIONS.md)):

- **Node IP on multi-homed hosts.** vLLM advertises its zmq queues at
  `ray.util.get_node_ip_address()`. The default heuristic picks the default-route
  interface, which on a router/multi-NIC box is often not the cluster LAN. Set
  `BEAM_NODE_IP` (or `VLLM_HOST_IP`) per node to the reachable address.
- **Bidirectional reachability.** The all-reduce and the per-worker response
  queues need the driver to reach the workers (driver→worker), not just
  worker→driver. A default-deny host firewall (e.g. ufw) that allows the
  worker→head direction can still silently stall the head→worker queues. Open the
  cluster subnet between nodes.
- **Per-node interpreter for heterogeneous images.** beam launches each actor
  with `BEAM_WORKER_CMD` (default `python3 -m ray._worker`). When a node's image
  keeps vLLM in a venv rather than the system Python (so `python3` can't import
  it), set `BEAM_WORKER_CMD` on that node's daemon container to the venv's
  interpreter, e.g. `-e BEAM_WORKER_CMD='/opt/venv/bin/python -m ray._worker'`.
  Nodes may run different images/arches; only the Python *minor* version must
  match across the cluster (cloudpickle bytecode).

## Keep the shim in sync with vLLM

`scripts/scan_vllm_ray.py` statically scans a vLLM checkout for every `ray.*`
symbol it uses and checks the shim covers it (out-of-scope features like
ray.data / ray.serve / compiled-DAG are reported, not failed). Run it on a vLLM
bump: CI's `vllm-surface` job runs the same scan, but it is allowed to fail, so
this local run is what actually catches a new symbol.

    git clone --depth 1 https://github.com/vllm-project/vllm /tmp/vllm
    uv run --with 'cloudpickle>=3.1.2,<4' python scripts/scan_vllm_ray.py --src /tmp/vllm

## Environment

| var | meaning |
|-----|---------|
| `BEAM_NUM_GPUS`    | override detected GPU count (non-negative integer; omit to count `/dev/nvidia*`) |
| `BEAM_NODE_IP`     | advertise this address (else `VLLM_HOST_IP`, else default-route IP) |
| `BEAM_BIND_ADDRESS` | address the head's control port binds (default `0.0.0.0`, every interface) |
| `BEAM_RUNTIME_DIR` | daemon state dir (default `~/.beam`; keep the path under ~100 bytes, the AF_UNIX socket limit) |
| `BEAM_SOCK`        | actor/worker daemon socket; set per actor by the daemon, and an operator override on the path recorded in `daemon.json` for the shim client |
| `BEAM_WORKER_CMD`  | how to launch a python actor (default `python3 -m ray._worker`) |
| `BEAM_BOOTSTRAP`   | force the bootstrap that normally runs only inside a container |
| `BEAM_TIMEOUT`     | cap every control-plane timeout (seconds); unset = production budgets |
| `BEAM_SLEEP`       | `module:callable` delay hook: `hook(seconds)` returns an awaitable in the daemon, `None` in the shim (a shim hook must be synchronous) |
| `BEAM_CLOCK`       | `module:callable` returning the current time in seconds (shim deadlines) |
| `BEAM_SEED`        | derive node ids from this seed instead of OS entropy (reproducible runs) |

`BEAM_TIMEOUT`, `BEAM_SLEEP`, `BEAM_CLOCK` and `BEAM_SEED` are the determinism
seams: set them and the same daemon code runs on a virtual clock (backoffs and
retries collapse instantly, budgets shrink) with ids that follow from one seed,
which is what makes a control-plane run drivable from a single seed instead of
from real time and OS entropy. Unset in production, so timings are unchanged.

Every operator-set value is read through `python/ray/_config.py` and validated
where it is read: a non-numeric or negative `BEAM_NUM_GPUS`, or a `BEAM_NODE_IP`
that is not an IP literal, fails at `ray start` with a one-line `beam:` message
instead of being used (a wrong advertised IP otherwise surfaces much later as a
cluster that forms and then hangs). An empty value counts as unset, so
`-e BEAM_NODE_IP` with no `=value` falls back to the documented chain rather than
advertising "".

The determinism seams (`BEAM_TIMEOUT`, `BEAM_SEED`, the shim's `BEAM_SLEEP`) are
read by the daemon and the shim directly rather than through `_config.py`, so a
test can change them mid-run. Two more are resolved once at import, so they must
be in the environment before the process starts: `BEAM_CLOCK` (shim deadlines)
and the daemon's `BEAM_SLEEP`. `BEAM_WORKER_CMD`, the seam a crash/restart
simulator drives, is read per spawn through `_config.worker_cmd()`. See
[docs/DEVELOPMENT.md](docs/DEVELOPMENT.md#deterministic-simulation-and-replay).

## Not implemented (by design)

Object store for large data, fault tolerance/actor restart, autoscaling, the
dashboard, non-actor tasks, and `VLLM_USE_RAY_COMPILED_DAG`. vLLM's distributed
inference path needs none of these.

## Security / trust model

beam's control plane is **unauthenticated**, exactly like Ray's. The head binds
its TCP port (default 6379) on `0.0.0.0` — set `BEAM_BIND_ADDRESS` to the
cluster LAN address to bind one interface instead, or use a firewall — and the
protocol carries cloudpickled payloads that worker daemons unpickle and execute.
Anyone who can reach the port can run code as the daemon user: create actors
(pickle payloads they choose) on any node, kill anyone else's actors, reserve
every GPU, read any object, and register as a node with a self-declared address.
**Run it only on a trusted, private network** (a cluster subnet / VPC), never
exposed to the internet. This is the same posture Ray documents for its own 6379.
Set `--node-ip` to advertise a specific address; keep the port behind your
firewall/security group. [docs/THREAT_MODEL.md](docs/THREAT_MODEL.md) has the
full model with file references; [SECURITY.md](SECURITY.md) has the disclosure
policy.

## License

[GNU AGPL-3.0-or-later](LICENSE). Copyleft: changes to beam stay open, and
because it runs as an inference service, the AGPL network clause means anyone
offering a modified beam over a network must make their source available. beam
imports cleanly into other-licensed code (vLLM is Apache-2.0); the copyleft
covers beam and its derivatives, not the model you serve or the rest of your
stack.

The full AGPL text ships inside the wheel and sdist, and every GitHub release
carries a CycloneDX SBOM (`beam-sbom.cdx.json`) listing each artifact with its
hash, so a consumer can trace the grant and the dependency set without the
source repo.
