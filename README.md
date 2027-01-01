<div align="center">

# Core 0

**The First Open-Source Modular Bus Model (MBM)**

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![CI](https://github.com/rkcth/core0/actions/workflows/ci.yml/badge.svg)](https://github.com/rkcth/core0/actions/workflows/ci.yml)
[![HuggingFace: rkcth/Core0-500M-dev](https://img.shields.io/badge/HuggingFace-Core0--500M--dev-yellow.svg)](https://huggingface.co/rkcth/Core0-500M-dev)
[![Live Training](https://img.shields.io/badge/Live%20Training-Day%201%20%C2%B7%200.52B%20tok-0ea5e9.svg)](docs/day_001_eval.json)

[**Public Roadmap**](ROADMAP.md) · [**3-Minute Visual Guide**](docs/HOW_CORE0_WORKS.md) · [**Technical Whitepaper & Quickstart**](docs/WHITEPAPER.md) · [**3-Core & Bus ABI v1 RFC**](core0_lab/16_3CORE_ARCHITECTURE_AND_ABI_V1_RFC.md) · [**4× 3090 Donor Quickstart**](core0_lab/sidecar_forge/DONOR_QUICKSTART_4X3090.md) · [**Sidecar Dataset Spec**](core0_lab/sidecar_forge/DATASET_SPEC.md) · [**HuggingFace Weights & Tokenizer**](https://huggingface.co/rkcth/Core0-500M-dev)

</div>

---

## What We Are Building (The Mission)

**Our mission:** Break the "monolithic giant model" trap by building an open-source, Lego-brick AI computer (**`Core 0`** + [**`Radiance Omni`**](https://github.com/rkcth/radiance-omni)) that runs privately on everyday hardware — from a phone or laptop CPU up to a home multi-GPU rig — and lets anyone upgrade individual skills, languages, reasoning, or vision without starting over or sending private data to frontier clouds.

**The Problem:** Today local AI is trapped between two extremes — small `3B–8B` models that burn ~90% of their weights memorizing trivia and syntax, or giant `70B–600B` monoliths and frontier clouds that demand massive VRAM or surrender privacy, and force you to throw everything away every time you want a new capability.

### The Four Pillars

1. **Separate Thinking from Memorizing** — Keep `Core 0` compact (`~500M` / `~275 MB` Q4) and focused on reasoning, paired with `0 B` VRAM System RAM/SSD Engrams and `RDM-Lite` visual memory, a compiled C++ `<c>`/`<kb>`/`<sym>` REPL for exact computation and lookup, and adaptive `R = 1..16` thinking loops.
2. **One Open "Motherboard" Standard (`Core0 Bus ABI v1`)** — Plug in hot-swappable Domain Sidecars (`Coding`, `STEM`, `Prose`, `Portuguese`, and more), a swappable **`Reasoning Core`** (`S / M / L / XL`), and a swappable **`Perception Core`** (Vision, Video, Audio, 3D, Computer Control + swappable `GUI`/`Speech`/`Image`/`3D`/`Video` packs) scaling smoothly across 5 hardware tiers using the exact same community sidecars.
3. **100% Open, Private, Uncensored Base + User-Controlled Safety** — `Apache-2.0` code, weights, and open data, paired with reversible `core0-guard-forge` profiles for opt-in age-appropriate, family, or domain guardrails controlled by the user.
4. **Ship Real Tools Today, Falsify Tomorrow Empirically** — Ship usable local AI tooling today (**`Radiance Omni`**) while subjecting every architectural claim to hostile clean-context red-teaming and strict isolated `0 / A / B / A+B` real-silicon gates.

> **Read the full blueprint:** [**Public Roadmap (`ROADMAP.md`)**](ROADMAP.md) (5-tier hardware ladder, live silicon gate receipts, and release milestones) · [**3-Core Architecture & Bus ABI v1 RFC (`core0_lab/16_3CORE_ARCHITECTURE_AND_ABI_V1_RFC.md`)**](core0_lab/16_3CORE_ARCHITECTURE_AND_ABI_V1_RFC.md) (locked bus contract and independent adversarial audits).

---

## What is a Modular Bus Model (MBM)?

Under the hood, a **Modular Bus Model (MBM)** implements that Lego-brick design like a **computer motherboard** around a **standardized internal bus**, separating intelligence into four specialized subsystems:

1. **A Compact Reasoning Core** — small, fast neural weights devoted almost entirely to thinking, planning, and synthesis.
2. **A Deterministic Code Bus** — compiled native code (C++) runs inline in microseconds for exact math, offline lookups, memory eviction, and verbatim copying instead of making neural weights guess.
3. **A Zero-VRAM Memory Bus** — massive external factual lookup tables streamed directly from host RAM with zero GPU VRAM cost.
4. **Plug-In Expansion Sockets** — standardized hidden-state sockets where hot-swappable specialist modules (Coding, STEM, Prose, custom domains) and safety/style controllers snap in and out **without ever retraining the base core**.

---

## Our Implementation: Core 0 (`Core0-500M` + `Core0 Bus ABI v1`)

![Core 0 — Fusion of C++ Code & Neural Weights](docs/images/01_big_picture.jpg)

**Core 0** is the first open-source (`Apache-2.0`) implementation of the Modular Bus Model architecture. Instead of wasting billions of GPU weights on memorization or fuzzy arithmetic, Core 0 devotes **92% of its `~275 MB` Q4 trunk** (`Core0-500M`) purely to reasoning and planning, wired over one immutable open bus (**`Core0 Bus ABI v1`**).

### Inside the Bus: How Core 0 Fits Together

![Inside Core0 Bus ABI v1 — How the Pieces Fit Together](docs/images/02_bus_architecture.jpg)

`Core0-500M` pairs a looped `2+4+2` reasoning core (`H=2304`, `64K uint16`) with three deterministic bus companions: a **`54 µs` C++17 `<c>` coprocessor** for exact math, offline search, and symbols; **zero-VRAM INT4 Engram tables** streamed from host RAM (`>25%` token savings); and **call-stack KV frames + byte-exact `<ptr>` copying** (`20.1×` smaller scratchpad memory). Because core loops share Layer-1 KV cache, built-in `R=1→4` self-speculation runs **`1.40×` faster** at zero extra VRAM.

### Plug-In Expansion Sockets & Domain Packs

![Plug-and-Play Domain Packs — Trained to Welcome Unseen Sidecars](docs/images/03_modular_packs.jpg)

Core 0's four hidden-state sockets are co-trained alongside rotating "sparring" sidecars so the frozen `~275 MB` core welcomes brand-new unseen specialists cleanly — without losing standalone quality or breaking prompt KV caches between turns. Our upcoming flagship **`1.5B-A100M` Coding Sidecar** fits in **`~870 MB` Q4** (`~1.15 GB` total VRAM with the core), pairs with **`13 KB` CPU-forged `core0-guard-forge`** style/guardrail vectors, and stays 100% forward-compatible with future **`Core0-1.0B`** cores.

### Open-Science Roadmap & Live Progress

![Core 0 Open-Science Roadmap & Real-Silicon Scorecard](docs/images/04_roadmap_and_scorecard.png)

- **Live Pretraining Now (`Stage C3`):** `Core0-500M` is training openly on local **`2× AMD Radeon AI PRO R9700`** hardware at **`$0` cloud spend** (`18.8K tok/s`, **Day 1: `0.52B` tokens**, Train CE `11.13 → 2.76`, `0` NaNs) with daily public receipts in [`docs/day_001_eval.json`](docs/day_001_eval.json).
- **Public Milestone Releases:** Open **`Apache-2.0`** weights ship at **`5B`**, **`10B`**, and **`20B`** tokens on [`rkcth/Core0-500M-dev`](https://huggingface.co/rkcth/Core0-500M-dev), followed by our flagship Coding, STEM, and Human Prose packs.
- **Community Nightly Compute:** Spare workstation GPUs can plug into repeatable **`7–8 hrs/night`** zero-loss shifts via our detached `--until-hhmm` Docker runner with atomic resume and full public attribution.

---

## Go Deeper

| Resource | What's Inside |
| :--- | :--- |
| [**Public Roadmap (`ROADMAP.md`)**](ROADMAP.md) | Full Stages `C0`–`C7` plan, verified silicon gate receipts (`E1`, `E1-Scale-M`, `E2`, `E3-v3`, `E4a/E4b`, `M1a`, `P0`, `G1`), 3-Core Motherboard Architecture, 5-Tier Hardware Ladder, `Gate R-Loop`, and `RDM-Lite` |
| [**3-Minute Visual Guide (`docs/HOW_CORE0_WORKS.md`)**](docs/HOW_CORE0_WORKS.md) | Plain-English walkthrough of the MBM architecture, a concrete worked `<c>/<frame>/<ptr>` trace, and the nightly compute guide |
| [**Full Technical Details & Whitepaper (`docs/WHITEPAPER.md`)**](docs/WHITEPAPER.md) | Complete R9700 silicon gate scorecards, Day-1 evaluation breakdowns, architecture specs, and CPU-only Quickstart & build commands |
| [**3-Core Architecture & Bus ABI v1 RFC (`core0_lab/16_3CORE_ARCHITECTURE_AND_ABI_V1_RFC.md`)**](core0_lab/16_3CORE_ARCHITECTURE_AND_ABI_V1_RFC.md) | 3-Core (`Core 0` / `Reasoning` / `Perception`) motherboard roadmap, hardened `Bus ABI v1`, `R=1..16` loop plan, and clean-context adversarial audits ([Carbon](core0_lab/15_CARBON_ADVERSARIAL_3CORE_ABI_AUDIT.md), [Ergo](core0_lab/15_ERGO_ADVERSARIAL_3CORE_ABI_AUDIT.md)) |
| [**`0 → 5B` Phase-1 Retrospective Audit (`core0_lab/17_CARBON_5B_PHASE1_RETROSPECTIVE_AUDIT.md`)**](core0_lab/17_CARBON_5B_PHASE1_RETROSPECTIVE_AUDIT.md) | Independent clean-context Gemini Carbon High audit of `Core0-500M` (`0 → 5.0B` Phase-1), scaling fit, optimizer/Bloom/loop catches, and Phase-2 surgical pivot checklist |
| [**4× RTX 3090 Donor Quickstart (`core0_lab/sidecar_forge/DONOR_QUICKSTART_4X3090.md`)**](core0_lab/sidecar_forge/DONOR_QUICKSTART_4X3090.md) | Turnkey detached Docker launcher (`--box coding-1.5b`, `--box stem-1.5b`, `--box lang-228m`), 5-min smoke test, and zero-loss morning curfew cron |
| [**Sidecar Dataset Spec & Packer (`core0_lab/sidecar_forge/DATASET_SPEC.md`)**](core0_lab/sidecar_forge/DATASET_SPEC.md) | Agent-ready permissive SPDX dataset playbook + CPU-only `pack_sidecar_shards.py` with `0.0%` Sealed-Vault decontamination and `--verify-only` audit |
| [**Prose, Chat, Portuguese & Kid-Safe Dataset Hunt (`core0_lab/sidecar_forge/PROSE_CHAT_DATASET_HUNT.md`)**](core0_lab/sidecar_forge/PROSE_CHAT_DATASET_HUNT.md) | Live-verified permissive-SPDX human prose, multi-turn chat, Brazilian Portuguese (`pt-BR`), and age-band conditioning dataset audit & packing recipes |
| [**HuggingFace Hub (`rkcth/Core0-500M-dev`)**](https://huggingface.co/rkcth/Core0-500M-dev) | Frozen `64K` (`uint16`) tokenizer, code-safe Engram LUT, SPDX corpus manifest, daily eval receipts, and upcoming milestone weights |

<div align="center">

<sub>100% Open-Source under the <a href="LICENSE">Apache License 2.0</a> · Built openly on local silicon at $0 cloud spend</sub>

</div>
