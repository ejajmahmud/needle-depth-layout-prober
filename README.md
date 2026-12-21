# Needle Depth Layout Prober ⚡

<p align="center">
  <img src="assets/architecture.svg" alt="Needle Depth Layout Prober Architecture" width="100%">
</p>

<p align="center">
  <a href="https://github.com/ejajmahmud/needle-depth-layout-prober/releases"><img src="https://img.shields.io/github/v/release/ejajmahmud/needle-depth-layout-prober?color=blue&label=version" alt="GitHub release"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License: MIT"></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/python-3.9+-3776AB.svg?style=flat&logo=python&logoColor=white" alt="Python 3.9+"></a>
  <a href="https://github.com/ejajmahmud/needle-depth-layout-prober/actions"><img src="https://img.shields.io/badge/tests-passing-brightgreen.svg" alt="Tests"></a>
</p>

**Needle Depth Layout Prober** is a production-ready developer tool and connector: Injects verifiable canary needles across stratified depth percentiles in long documents, scores recall by depth bucket, and outputs U-curve diagnostics.

---

## 🚀 Problem Statement

Long-context LLM deployments often pass short unit tests while silently failing lost-in-the-middle recall between 30% and 70% context depth under production filler.

---

## ⚡ Architecture Flow

```mermaid
flowchart LR
    Haystack["Document Haystack + Canaries"] --> Inject["Stratified Depth Injector (0-100%)"]
    Inject --> Probes["Evaluated Probe Payloads"]
    Probes --> Eval["Answer Key & Bucket Scorer"]
    Eval --> UCurve["U-Curve Dip & Diagnostics"]
```

---

## 📊 Performance Benchmarks

| Metric | Single End-of-Prompt Test | Random Depth Probe | Needle Depth Layout Prober | Improvement |
|---|---|---|---|---|
| Middle-Depth Coverage | 0% (blind spot) | Uneven sampling | Stratified 0-100% grid | **Full U-curve visibility** |
| Sentence Boundary Safety | Often splits words | Splits words | Clean sentence alignment | **Zero artifact leakage** |
| Regression Triage Time | Manual log review | Pass/fail scalar | Bucketed dip & flag report | **Pinpoints rot zone** |

---

## 🛠️ Installation & Quickstart

```bash
pip install needle_depth_layout_prober
```

### Python API

```python
from needle_depth_layout_prober import (
    CanaryNeedle,
    evaluate_probe_responses,
    generate_probe_suite,
)

haystack = " ".join(f"Background log sentence number {i} records nominal latency." for i in range(60))
needles = [CanaryNeedle("n1", "The emergency override code is FALCON-742.", "FALCON-742")]
placements = generate_probe_suite(haystack, needles, depth_percentiles=(5, 50, 95))
responses = {placements[0].probe_id: "FALCON-742", placements[1].probe_id: "unknown", placements[2].probe_id: "FALCON-742"}
report = evaluate_probe_responses(placements, responses)
print(report.overall_recall, report.u_curve_dip, report.middle_vulnerability_flag)
```

### CLI Usage

```bash
needle-depth-layout-prober --help
```

---

## 📄 License

MIT License © 2026 Ejaj Mahmud
