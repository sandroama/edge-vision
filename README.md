<div align="center">

# edge-vision

### A harness for exporting, quantizing, pruning and timing a vision model on CPU, with bootstrap intervals. The GPU lane is written but has not run.

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![CI](https://github.com/sandroama/edge-vision/actions/workflows/ci.yml/badge.svg)](https://github.com/sandroama/edge-vision/actions/workflows/ci.yml)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)](https://docs.astral.sh/ruff/)

[**Quickstart**](#quickstart) · [**Usage**](docs/USAGE.md) · [**Development**](docs/DEVELOPMENT.md) · [**API**](docs/API.md) · [**Build plan**](BUILD_PLAN.md) · [**Research questions**](docs/research_questions.md) · [**Evaluation report**](docs/EVALUATION_REPORT.md) · [**Next steps**](NEXT_STEPS.md)

</div>

## Summary

edge-vision exports a vision model to ONNX, applies dynamic INT8 quantization and two kinds of pruning, and times each
variant on ONNX Runtime's CPU provider (one thread, 200 timed passes per model) with p50/p95/p99 latency and
percentile-bootstrap intervals computed from raw samples that are checked into the result files. Every number so far
comes from a small, randomly initialized stand-in model with RT-DETR's input and output shapes (640×640 image in,
300 queries × 80 classes out, 836,688 parameters). It is not RT-DETR, it has no trained weights, and no accuracy
number exists. The GPU lane (TensorRT FP32/FP16/INT8 engines, NVML power sampling, an mAP × latency × watts
frontier) is written and tested against mocks only; it has never run on a GPU, and the committed frontier file is
empty. MobileSAM is not implemented.

## Measured results (CPU, stand-in model)

Measured on one Apple-silicon Mac (macOS arm64, onnxruntime 1.26.0, one thread). Sizes and ratios are the portable
part; absolute milliseconds are specific to that machine.

| Experiment | Result | Source |
|---|---|---|
| Dynamic INT8 (`quantize_dynamic`) | ONNX file 3,349,556 → 919,912 bytes (**72.5% smaller**), but about **3× slower**: p50 1.27 ms → 3.87 ms (a second run in the pruning study measured 3.03× slower). On a graph this small, per-op quantize/dequantize overhead dominates. | [phase3_cpu_int8.md](docs/results/phase3_cpu_int8.md) |
| L1 mask pruning, 20–80% sparsity | No useful change: raw ONNX size stayed at 3,270.47 KiB and latency ratios stayed between 0.974 and 1.014 with no trend, because the zeros are still stored and multiplied densely. Only the gzip-compressed size fell (3,027 → 934 KiB at 80%). | [phase4_cpu_pruning.md](docs/results/phase4_cpu_pruning.md) |
| Structured channel removal, 20–80% | At 80%: raw ONNX size **−78.8%** (692 KiB), parameters 836,688 → 176,652, latency **0.545×** baseline (bootstrap interval 0.535–0.554). Cost without retraining: logit cosine similarity to the unpruned model of 0.988 / 0.941 / 0.921 / 0.901 at 20 / 40 / 60 / 80%. This is a fidelity proxy on an untrained model, not accuracy. | [phase4_cpu_pruning.md](docs/results/phase4_cpu_pruning.md) |
| Stacked with INT8 | Structured 40% + INT8: **82.4% smaller**. Mask 40% + INT8 stayed at the INT8-only size. | [phase4_cpu_pruning.md](docs/results/phase4_cpu_pruning.md) |
| GPU lane (TensorRT latency, NVML watts, Pareto frontier) | **Not run.** Code is tested against mocks only. `phase5_pareto.json` has zero rows; the loader refuses unmeasured or mock rows. | [NEXT_STEPS.md](NEXT_STEPS.md) |

What is still missing: a trained RT-DETR export, COCO mAP for FP32 and INT8 on fixed image IDs, and a TensorRT + NVML
run on a GPU. The harness refuses to build a frontier until those rows exist.

---

## The question it is built to answer

At a fixed latency or power budget, which (model, precision, compile target) configuration gives the best quality?
The CPU lane answers the size and latency part on a stand-in model today. Quality (mAP) and power (watts per frame)
need a trained model and a GPU run, which have not happened ([NEXT_STEPS.md](NEXT_STEPS.md)).
---

## The 5 Research Questions

- **RQ-E1.** Accuracy retention under PTQ: how does mAP@COCO degrade FP32 → FP16 → INT8 (per-tensor vs per-channel) for RT-DETR-R50?
- **RQ-E2.** Distillation gain at fixed latency: at a fixed p95 budget, can a distilled R18 student beat a quantized R50 teacher on mAP?
- **RQ-E3.** Compile-pipeline speed-up: PyTorch eager → ONNX → TensorRT INT8 — per-stage latency, FPS, memory; ONNX-CPU as the no-GPU baseline.
- **RQ-E4.** Power-latency frontier: watts/frame (NVML), p95 latency, thermal throttling under sustained 15-min load. **The headline plot.**
- **RQ-E5.** Promptable seg head bolt-on: adding MobileSAM after detection — what does it cost, and does the joint pipeline still hit ≥30 FPS on a desktop GPU? (Planned; MobileSAM is not implemented.)

Full RQ definitions: [docs/research_questions.md](docs/research_questions.md). Phase plan: [BUILD_PLAN.md](BUILD_PLAN.md).

---

## Architecture

```mermaid
flowchart LR
    Img([Image / Video Frame]) --> Pre[Preprocess<br/>resize + normalize]
    Pre --> Det[RT-DETR<br/>FP32 / FP16 / INT8]
    Det --> Out([Detections])
    Det --> SegPrompt[Bbox prompts]
    SegPrompt --> Seg[MobileSAM<br/>FP16 / INT8]
    Seg --> Mask([Masks])

    Det -.-> Profile[NVML power · CUDA-event latency · GPU memory]
    Seg -.-> Profile
    Profile --> Pareto[Pareto Aggregator<br/>mAP × p95 × watts]

    classDef ml fill:#e1f5ff,stroke:#0288d1
    classDef io fill:#fff3e0,stroke:#f57c00
    classDef profile fill:#ffe0e0,stroke:#d32f2f
    class Det,Seg ml
    class Img,Out,Mask io
    class Profile,Pareto profile
```

This is the planned design. Only the ONNX export, INT8 and pruning steps on CPU have produced results; the RT-DETR weights, MobileSAM, NVML profiling and the Pareto plot have not run.

---

## Hardware targets

| Target | Status | Role |
|---|---|---|
| NVIDIA GPU (TensorRT + NVML) | ⏳ designed, not run | TensorRT FP16/INT8 engines + sustained NVML power runs; code is tested against mocks only |
| CPU-only via ONNX Runtime | ✅ measured | The only lane with results so far (one Apple-silicon Mac, one thread) |
| Jetson Orin Nano | 🟡 stub | Phase-7 placeholder; ONNX-first pipeline makes deploying a config change |

The plan has two lanes, a GPU lane and a CPU lane, reported separately. Only the CPU lane has run. Nothing is deployed.

---

## Quickstart

```bash
git clone https://github.com/sandroama/edge-vision.git && cd edge-vision

# Set up environment
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# Verify the package
make test       # pytest tests/  → scaffold green
make smoke      # Phase 1+ → run RT-DETR on a 16-image COCO subset

# Compile + bench (Phase 2+)
make export-onnx      # torch → ONNX
make build-trt        # ONNX → TensorRT engine (FP16)
make bench            # p50/p95/p99 latency + FPS

# Power sweep (Phase 5+)
make power-sweep      # 15-min sustained run, NVML samples, thermal log

# Live demo (Phase 6+)
make api              # http://localhost:8000/docs
make ui               # http://localhost:8501
```

GPU paths require the `[gpu]` extras: `pip install -e ".[dev,gpu]"`. CPU-only path works without TensorRT.

---

## What works today

Status legend: **✅ wired + tested** = code complete and exercised by CPU/mock tests in CI · **🟢 GPU-pending** = code wired and CPU/mock-tested, but the *headline numbers* need an RTX-class GPU run ([NEXT_STEPS.md](NEXT_STEPS.md)) · **⏳ Phase 6** = not yet started.

| Module | Status | What it does |
|---|---|---|
| Project scaffold | ✅ wired + tested | Repo skeleton + CI + Makefile + module tree (Phase 0) |
| `schemas.py` | ✅ wired + tested | `BoundingBox`, `Detection`, `GroundTruthBox`, `Image`, `ImageDetections` (Phase 1) |
| `data/coco_loader.py` | ✅ wired + tested | `CocoDataset.from_json` (real) + `.synthetic` (CI) + COCO round-trip (Phase 1) |
| `data/preprocessor.py` | ✅ wired + tested | numpy-only letterbox + ImageNet normalize + un-letterbox (Phase 1) |
| `models/rtdetr_wrapper.py` | 🟢 GPU-pending | `MockRTDetrDetector` ✅ tested; `RTDetrDetector` (HF, lazy-imported) needs GPU (Phase 1) |
| `evaluation/coco_eval.py` | ✅ wired + tested | pycocotools mAP backend + simple-IoU fallback (Phase 1) |
| `scripts/run_baseline_smoke.py` | ✅ wired + tested | `--backend mock\|rtdetr`, `--eval-backend auto\|pycocotools\|simple` (Phase 1) |
| `inference/latency_harness.py` | ✅ wired + tested | CUDA-event + perf_counter p50/p95/p99 with auto-dispatch (Phase 2) |
| `models/tiny_model.py` | ✅ wired + tested | RT-DETR-shaped tiny detector for CI export tests (Phase 2) |
| `compile/onnx_export.py` | ✅ wired + tested | torch.onnx export, opset 17, `verify_onnx` returns full graph metadata (Phase 2) |
| `compile/onnxrt_cpu.py` | ✅ wired + tested | ONNX Runtime CPU executor + `make_callable` for the latency harness (Phase 2) |
| `compile/trt_build.py` | 🟢 GPU-pending | TensorRT FP32/FP16 builder (build-time path GPU-gated); INT8 calibrator hook for Phase 3 |
| `scripts/run_compile_smoke.py` | ✅ wired + tested | `--stage onnx\|onnxrt\|trt\|all` end-to-end pipeline check (Phase 2) |
| `scripts/run_latency_sweep.py` | 🟢 GPU-pending | Multi-backend latency bench writing JSON for the Pareto aggregator (Phase 2) |
| `quantization/calib_dataset.py` | ✅ wired + tested | Uniform / stratified / first sampling + `BatchProvider` (Phase 3) |
| `quantization/trt_int8.py` | 🟢 GPU-pending | TRT INT8 PTQ with entropy calibrator + cache (Phase 3) |
| `quantization/onnx_qdq.py` | ✅ wired + tested | ONNX QDQ **static** quantization, per-channel QInt8 default (Phase 3, CPU; the data-bearing RQ-E1 path) |
| `scripts/bench_cpu_int8.py` | ✅ **measured** | ONNX **dynamic** INT8 (`quantize_dynamic`) — real CPU size + p50/p95/p99 latency + bootstrap CIs, **no GPU** ([phase3_cpu_int8.md](docs/results/phase3_cpu_int8.md)) |
| `evaluation/quant_eval.py` | ✅ wired + tested | `QuantizationDelta`, per-class drop ranking, `summary_table` (Phase 3) |
| `distillation/loss.py` | ✅ wired + tested | `LogitKDLoss` (KL+T²) + `FeatureKDLoss` (MSE) + `CombinedDetectionKDLoss` (Phase 4) |
| `distillation/student_train.py` | 🟢 GPU-pending | R50 → R18 KD loop; CPU tiny-smoke ✅, ~50-epoch GPU run pending (Phase 4) |
| `pruning/structured_prune.py` | ✅ wired + tested | L1 + random *mask* pruning + `remove_pruning` (Phase 4); measured null effect on dense CPU size/latency — see `bench_cpu_pruning.py` row |
| `scripts/bench_cpu_pruning.py` | ✅ **measured** | Pruning axis on CPU — L1-mask sparsity sweep {20/40/60/80%} + pruned+INT8 stacking; sizes (raw + gzip), p50/p95 + bootstrap CIs, output-fidelity proxy, **no GPU** ([phase4_cpu_pruning.md](docs/results/phase4_cpu_pruning.md)) |
| `profiling/nvml_power.py` | 🟢 GPU-pending | `PowerMonitor` (pynvml, 100 ms) + `MockPowerMonitor` ✅ tested (Phase 5) |
| `profiling/thermal_runner.py` | 🟢 GPU-pending | `run_sustained` + clock-throttle detection; mock path ✅ tested (Phase 5) |
| `profiling/cpu_profile.py` | ✅ wired + tested | psutil CPU% + RSS + TDP-scaled watt estimate (Phase 5) |
| `evaluation/pareto_aggregator.py` | ✅ wired + tested | `dominates` / `pareto_frontier` / `write_report` → `phase5_pareto.{md,json}` (Phase 5) |
| `dashboard/pareto_plot.py` | ✅ wired | Streamlit Plotly Pareto scatter; placeholder when no JSON present (Phase 5) |
| `models/mobilesam_wrapper.py` | ⏳ Phase 6 | MobileSAM with detector-bbox prompts |
| `dashboard/live_demo.py` | ⏳ Phase 6 | Streamlit live-webcam detection + segmentation |
| `api/main.py` | ⏳ Phase 6 | FastAPI `/v1/detect`, `/v1/segment`, `/v1/explain`, `/health` |

**191 test functions across 24 files** — the CPU-runnable suite is green; only the GPU/TensorRT-gated tests skip.

- **CI / fast subset** (`pytest -m "not gpu and not trt and not slow"`): **150 passed, 2 skipped (TensorRT-gated), 30 deselected**.
- **Full local suite** (`pytest -q`, Python 3.11, torch 2.12 / onnx 1.21 / ONNX Runtime 1.26, CPU-only): **183 passed, 8 skipped, 0 failed**. Of the 8 skips, 5 are TensorRT-gated and **3 are torch≥2.12 toolchain drift, version-guarded to skip cleanly** — they pass on the project's targeted `torch>=2.4` floor. The drift is upstream dependency behavior, not project-logic bugs: torch 2.12's dynamo exporter forces ONNX opset 18 over the pinned 17, and its `nn.utils.prune.l1_unstructured` (unstructured weight pruning on the tiny CI `Conv2d` layers) zeros 0 weights at amount=0.3 — so reported sparsity is 0.0 and the follow-up `prune.remove` then errors.

Run `make test` for the sweep; `make smoke` runs the mock baseline end-to-end with no GPU. The packaged `edgevision-smoke` console command (after `pip install -e .`) runs the same mock baseline from any directory.

---

## Repository layout

```
edge-vision/
├── README.md, BUILD_PLAN.md, DEPLOYMENT.md, LICENSE, Makefile, pyproject.toml
├── configs/                    # YAML per experiment (Hydra-style)
├── data/                       # gitignored — COCO val2017 / train2017
├── checkpoints/                # gitignored — .pth, .onnx, .engine artifacts
├── notebooks/                  # exploration
├── tests/                      # pytest
├── scripts/                    # smoke + ablation + bench runners
├── docs/
│   ├── architecture.md
│   ├── research_questions.md
│   ├── USAGE.md                # end-user "how to run the CPU lane / smokes / dashboard"
│   ├── DEVELOPMENT.md          # contributor guide (tests, lint, markers, lane split)
│   ├── API.md                  # CLI + library surface today; planned HTTP API (Phase 6)
│   ├── EVALUATION_REPORT.md    # consolidated RQ-E1..E5 (filled at Phase 6)
│   └── results/                # phase{N}_*.md
├── dashboard/                  # Streamlit Pareto + live-camera demo
├── hf_space/                   # HF Space (ONNX-CPU fallback)
├── .github/workflows/ci.yml
└── src/edgevision/
    ├── data/                   # coco_loader, preprocessor
    ├── models/                 # rtdetr_wrapper, mobilesam_wrapper
    ├── distillation/           # student_train (KD: feature + logit)
    ├── pruning/                # structured_prune
    ├── quantization/           # calib_dataset, trt_int8, onnx_qdq
    ├── compile/                # onnx_export, trt_build, onnxrt_cpu
    ├── inference/              # latency_harness
    ├── profiling/              # nvml_power, thermal_runner, cpu_profile
    ├── evaluation/             # coco_eval, quant_eval, pareto_aggregator
    ├── dashboard/              # pareto_plot
    └── api/                    # FastAPI service
```

---

## What this project is NOT

- ❌ **Not "I trained YOLO on COCO."** The whole point is the deployment story, not the training story.
- ❌ **Not a Jetson project.** The planned targets are a desktop GPU (not yet run) and ONNX Runtime on CPU (measured); Jetson is a Phase 7 stub.
- ❌ **Not a custom-dataset project.** COCO only, deliberately, so every comparison stays apples-to-apples against published numbers.
- ❌ **Not a claim without a measurement.** Every reported number comes from a script and a result file checked into the repo. No mAP or watts/frame number exists yet, so none is reported.

---

## Datasets

- **COCO val2017 / train2017** — primary detection benchmark.
- **COCO val2017 calibration subset** (100–500 images) — used for INT8 PTQ calibration.

No custom or self-collected data. The constraint is intentional.

---

## License & credits

MIT (this repo). **Third-party licenses:** TensorRT, pycuda and NVML bindings target NVIDIA's proprietary SDKs (installed separately under NVIDIA's own licenses); model weights (RT-DETR, MobileSAM) follow their upstream Apache-2.0 releases; COCO images/annotations keep their own terms and are never committed.

References:
- [RT-DETR](https://arxiv.org/abs/2304.08069) — DETR-style real-time detection.
- [MobileSAM](https://arxiv.org/abs/2306.14289) — distilled, mobile-friendly SAM.
- [TensorRT](https://developer.nvidia.com/tensorrt) — NVIDIA's deep-learning inference compiler.
- [ONNX Runtime](https://onnxruntime.ai/) — cross-platform inference.
- [NVML / pynvml](https://developer.nvidia.com/management-library-nvml) — GPU power + thermal telemetry.
