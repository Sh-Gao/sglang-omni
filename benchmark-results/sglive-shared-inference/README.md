# SGLive shared inference benchmark · Independent SGLang runs

## Data and verification

The two independent ABBA sweeps cover 8 model-server processes, 52 measured waves and 348 measured sessions. Eight warm-up sessions are included separately in the raw files. All requests used a synthetic local page.

- [Download the complete measurement bundle](./sglive-abba-data.zip) and extract it before running the analysis. The archive includes every wave, every session, all eight metric traces, the patch, reproduction scripts and an offline report.
- [Comparison summaries](./summary.csv), [wave records](./waves.csv), [sessions](./sessions.csv), [run order](./order.csv), [GPU memory and startup](./resources.csv) and [server timeline](./lifecycle.csv) are also available directly.
- All timing coordinates in the released data share a relative origin. No client text, screenshots, authentication data, machine identifiers or console logs are included. Times, counts and verdicts were checked against the original measurements after reanalysis.
- Counts of attempted POSTs, dispatches and completions can differ. A cancelled request is not a completed generation. For late-change drafting at 16 sessions we observed 123 attempts, 110 queue records and 96 server completions. Across all waves 63 of 2,520 load polls failed. No failed poll was recorded as zero load.
- Inspect the two per-arm repetitions before drawing conclusions. No fixed concurrency threshold or general speedup is claimed.

## Inputs

GPU measurements use sgl-project/sglang-omni at fd8426ad0f246e4b31416f4802b1e189a992ca4e. Apply candidate.patch to that commit. During the run the branch was fast-forwarded to 2575d2248ec92bb899558b031929a8336b2267dc for a separate compatibility check. The patch applies unchanged to both commits. The benchmark driver is the exact blob d34598509df3426c2b7621276afebf6bfd5a6e36 tested on the GPU host. The published benchmark commit is f34e245f381247630814f7b2dfb2ef1dd1283893. The patch changes the example README and adds two files under examples/sglive/tests. The remaining scripts in the experiment bundle run outside the project.

Use a dedicated Linux host and a local copy of Qwen3.8-27B. Only SGLang serves model requests. The server and gateway use separate Python environments.

| Component | Reference setup |
| --- | --- |
| Accelerator | Four RTX A5000s, one TP4 server on the same cards 0–3 throughout |
| Server | Python 3.12.15, SGLang 0.5.19, torch 2.13.0+cu129, transformers 5.12.1, driver 570.195.03 |
| Gateway | Python 3.11.15, Playwright 1.66.1, Chromium 161.0.8219.4, the example gateway dependencies |
| Model | BF16, context 8192, priority scheduling, max running requests 16, static memory fraction 0.85, Triton attention, CUDA graphs off |
| Requests | Temperature 0, gateway line style, 3-step cap, 180 s session timeout. No ASR, audio or MTP speculative decoding |
| Page | 1280 × 800 offline context per session, two buttons, alternating Amber and Ocean, a numbered panel per session |

## Manual reproduction

Use the same GPUs and server configuration throughout. Start this command in the server environment with MODEL_PATH pointing to the checkpoint.

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false \
python -m sglang.launch_server --model-path "$MODEL_PATH" --served-model-name Qwen/Qwen3.8-27B \
  --tp 4 --host 127.0.0.1 --port 29877 --mem-fraction-static 0.85 --enable-priority-scheduling \
  --context-length 8192 --max-running-requests 16 --attention-backend triton --disable-cuda-graph \
  --enable-metrics --tool-call-parser qwen3_coder
```

From examples/sglive in the gateway environment, set MODE to the mode for the current row. Run only after the service is ready and /v1/loads reports four accelerators and one DP rank.

```bash
export CUDA_VISIBLE_DEVICES="" LISTEN_AHEAD=0 SPECULATE=0 EXECUTOR_PREFILL=0 EXECUTOR_DRAFT=0
endpoint=http://127.0.0.1:29877/v1
python tests/shared_run.py --base-url "$endpoint" --sessions 1 --modes off --rounds 1 --timeout 180 > warm.jsonl
sleep 1
python tests/shared_run.py --base-url "$endpoint" --sessions 1 2 4 8 16 --modes "$MODE" --rounds 1 --timeout 180 --collect-loads > stable.jsonl
# Only for rows 5 through 8, after the stable sweep
sleep 1
python tests/shared_run.py --base-url "$endpoint" --sessions 1 8 16 --modes "$MODE" --rounds 1 --timeout 180 --collect-loads --late-change > late.jsonl
```

Use a separate output directory per run. After each row, stop only the server started for that row, wait for the port and GPUs to return to idle, then launch the next fresh process. Starting new clients alone does not isolate the model cache.

| Run | Comparison | Arm | MODE | Workload after warm-up |
| --- | --- | --- | --- | --- |
| 01 | First vision step | A | off | stable |
| 02 | First vision step | B | speculate | stable |
| 03 | First vision step | B | speculate | stable |
| 04 | First vision step | A | off | stable |
| 05 | Click-settle draft | A | off | stable, late |
| 06 | Click-settle draft | B | draft | stable, late |
| 07 | Click-settle draft | B | draft | stable, late |
| 08 | Click-settle draft | A | off | stable, late |

Each process gets one unmeasured successful off-mode warm-up. The same service handles all concurrency levels inside that row. The late-change sweep follows the stable sweep, so its cache is not cold. No cache is shared across rows by a running model process, but disk-based kernel caches can remain. The release gate for the first launch was opened after verifying the server schema and the candidate snapshot. Startup is measured at readiness, excluding this wait. The same one-session warm-up was used in all rows.

## Automated reproduction

In a fresh directory on a dedicated host, copy run_abba.py and telemetry.py from this bundle. Copy the patched examples/sglive directory under examples/. Install httpx and nvidia-ml-py in the gateway environment along with the SGLive dependencies and Chromium. Use absolute paths for MODEL_PATH and SGLANG_PYTHON. The driver targets NVIDIA cards 0–3 and local port 29877. It checks initial utilization and memory and declines to start on a busy port or GPU. It only terminates its own server child. Review these settings before running on another machine.

```bash
export MODEL_PATH=/path/to/local/Qwen3.8-27B
export SGLANG_PYTHON=/path/to/sglang-environment/bin/python
touch GO
python -u run_abba.py > driver.log
```

To re-analyze the supplied measurements without a model, run `python analyze.py` and then `python compare.py` in the directory containing raw/. The first produces summary.csv, waves.csv, sessions.csv, resources.csv and results.json. The second generates order.csv, REPORT.md and report.html. To analyze a new run, place the eight numbered measurement folders under raw/ first. Only stats.json, warm.jsonl, stable.jsonl, metrics.jsonl and the applicable late.jsonl are required. Warm-ups do not count in the reported sample totals.

## Counters and limits

The patch was applied to a clean snapshot at 2575d22 and compared with the candidate before running the full SGLive tests. Run the commands in test-groups.txt from examples/sglive with GPU visibility disabled. The Linux run used six disjoint pytest processes after shutting down all inference servers. Windows used test_shared_run.py, test_frame_prefill.py, test_step_draft.py, test_speculate.py and test_config.py. The expanded Windows run required the missing uvicorn 0.52.4 in a separate test-only directory. The expanded Windows run passed 127 tests with 20 subtests. No model runs were repeated on the later upstream revision.

The lifecycle.csv file records non-overlapping launches and releases as seconds from the start of the first experiment, with an empty late-wave column for first-step comparisons. Process identifiers are omitted. The GPU baseline and ready, post-warm-up and post-test readings for that process are recorded in raw/*/stats.json. The bundled raw model metrics contain counters and measured resource usage, not server console output.

- First action is the gateway action event, not first token or visible display change. Total time ends at task termination. Success also requires the right click history. Context creation and evaluation of the final DOM are outside the timed request.
- Each batch uses one optional /v1/loads polling client. It waits 200 ms after each request and uses the gateway load timeout. Failed polls are reported separately. A missing peak is unknown, not idle. The script sums workers before taking each peak.
- The companion sampler reads NVML and the local /metrics endpoint about every 200 ms. It uses TP rank 0 when a tensor rank label is present. For gauges with priority subgroups it keeps the aggregate. The two sampled peaks can differ. Short bursts can be missed.
- Queue time uses differences of the SGLang queue histogram sum and count, in milliseconds per recorded model request. Counter boundaries are taken before the next wave begins for dispatch and just after the previous wave completes for completion. The number of attempted POSTs can exceed dispatch and completion counts if drafts are cancelled. These differences do not establish when GPU work stopped.
- GPU utilization is the arithmetic mean of in-wave NVML readings across four cards. Peak memory is the highest single-card reading. Extra memory over warm-up subtracts the same card's post-warm-up usage. Server startup includes model loading and the server's own warm-up until the ready log and successful load probe.
- P50 is the median and P95 uses nearest rank across available sessions. For each comparison, pool the two runs of the same arm, never the two distinct control groups. Inspect individual waves and both orderings. Sessions within a wave are correlated. There are only two fresh processes per arm, so do not infer a universal concurrency threshold or population P95.
