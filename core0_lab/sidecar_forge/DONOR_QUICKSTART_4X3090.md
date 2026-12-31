# Core 0 Sidecar Pack-Forge — 4× RTX 3090 Community Donor Quickstart (`Apache-2.0`)

Welcome! Thank you for donating overnight GPU time to train open-source (`Apache-2.0`) **Core 0 (`Core0-500M`) MoE Sidecar Packs** + **2×16d Tier-2 Cartridge Engrams**.

Everything runs inside one minimal, non-root Docker container with automatic **ZeRO-1** sharding, **4-way sharded Tier-1 Engram** (`~0.63 GiB/GPU`), **native `sm_86` BF16 Tensor Cores**, **zero-loss morning curfew checkpointing**, and **automatic resume** across nights.

---

## 1. Standard Donor Boxes

| Box | Command Flag | Sidecar Preset | Total / Active Params | Q4 Runtime VRAM | Expected Training VRAM / 3090 | Expected Throughput (`4× 3090`) |
|---|---|---|---|---:|---:|---:|
| **Box #1 — Flagship Coding** | `--box coding-1.5b` | `1_5b_a100m` (`64E` top-4, `d_ff=896`) + `2×16d` Tier-2 | `1.59B` / `101M` active | `~873 MB` (+ `161 MiB` RAM) | **`~14–16 GiB`** *(hard cap `22.0 GiB`)* | **`~45K–65K tok/s`** |
| **Box #1B — Flagship STEM** | `--box stem-1.5b` | `1_5b_a100m` (`64E` top-4, `d_ff=896`) + `2×16d` Tier-2 | `1.59B` / `101M` active | `~873 MB` (+ `161 MiB` RAM) | **`~14–16 GiB`** *(hard cap `22.0 GiB`)* | **`~45K–65K tok/s`** |
| **Box #2 — Language/Domain Factory** | `--box lang-228m --lang <lang>` | `228m_a28m` (`16E` top-2, `d_ff=512`) + `2×16d` Tier-2 | `228M` / `30M` active | `~125 MB` (+ `161 MiB` RAM) | **`~11–13 GiB`** *(hard cap `22.0 GiB`)* | **`~55K–75K tok/s`** |

Supported `--lang` domains for Box #2: `python`, `rust`, `cpp`, `typescript`, `sql`, `german`, `stem`, `math`, `physics`, `prose-en`, `chat`.

### Preparing & Packing Domain Datasets
See **[DATASET_SPEC.md](DATASET_SPEC.md)** and **[pack_sidecar_shards.py](pack_sidecar_shards.py)** for the turnkey, agent-friendly CPU dataset packer (enforces permissive SPDX licenses, exact dedup, `0.0%` Sealed-Vault decontamination, stranger-domain quarantine, exact Core 0 `64K` tokenization, and `--verify-only` cryptographic auditing). Pass **`--shard-dir <packed_output_dir>/train`** to `core0_donor_run.sh` so the deterministic `1%` validation split in `val/` stays held out.

---

## 2. One-Time Setup (~3 Minutes)

Prerequisites: Linux host with Docker, NVIDIA Container Toolkit (`docker run --gpus all`), and `4× RTX 3090` (`24 GB` each).

```bash
git clone https://github.com/rkcth/core0.git
cd core0

# Build the lean CUDA 12.4 (sm_86) image once:
docker build -f core0_lab/sidecar_forge/Dockerfile.cuda3090 -t core0-sidecar-forge:cuda3090 .
```

---

## 3. Step 1 — 5-Minute Bring-Up Smoke Test (Run First!)

Before downloading full datasets or launching overnight runs, run the 1-command smoke test to verify `4× RTX 3090` NCCL communication, VRAM `< 20 GiB`, `0` NaNs, atomic checkpointing, `.omnipack` export, and measured `tok/s`:

```bash
./core0_lab/sidecar_forge/core0_donor_run.sh start \
    --box coding-1.5b \
    --gpus 4 \
    --smoke-test \
    --output-dir "$HOME/core0_smoke_out"

# Watch live progress (takes ~2–5 minutes):
docker logs -f core0-sidecar-coding-1-5b-smoke
```

You should see `nan_count: 0`, `peak_reserved_gib < 20.0`, and `last_run_receipt.json` + `export/coding_1_5b_smoke.omnipack/` written cleanly under `$HOME/core0_smoke_out/coding_1_5b_smoke/`.

---

## 4. Step 2 — Launch Overnight Production Training (Zero-Loss Curfew!)

### Box #1 — Flagship `1.5B-A100M` Coding Sidecar
```bash
./core0_lab/sidecar_forge/core0_donor_run.sh start \
    --box coding-1.5b \
    --gpus 4 \
    --until-hhmm 07:00 \
    --timezone America/New_York \
    --trunk-checkpoint /data/core0_500m_latest \
    --shard-dir /data/shards/coding/train \
    --neg-anchor-dir /data/shards/core0_neg_anchor \
    --output-dir /data/core0_sidecars
```

### Box #1B — Flagship `1.5B-A100M` STEM Sidecar
```bash
./core0_lab/sidecar_forge/core0_donor_run.sh start \
    --box stem-1.5b \
    --gpus 4 \
    --until-hhmm 07:00 \
    --timezone America/New_York \
    --trunk-checkpoint /data/core0_500m_latest \
    --shard-dir /data/shards/stem/train \
    --neg-anchor-dir /data/shards/core0_neg_anchor \
    --output-dir /data/core0_sidecars
```

### Box #2 — Per-Language/Domain `228M-A28M` Sidecar (e.g., `rust`, `python`, or `math`)
```bash
./core0_lab/sidecar_forge/core0_donor_run.sh start \
    --box lang-228m \
    --lang rust \
    --gpus 4 \
    --until-hhmm 07:00 \
    --timezone America/New_York \
    --trunk-checkpoint /data/core0_500m_latest \
    --shard-dir /data/shards/rust/train \
    --neg-anchor-dir /data/shards/core0_neg_anchor \
    --output-dir /data/core0_sidecars
```

### Check Status or Stop Early (Zero Lost Steps!)
```bash
# Check container health & latest logs:
./core0_lab/sidecar_forge/core0_donor_run.sh status --box coding-1.5b

# Graceful stop anytime (sends worker-only SIGTERM -> atomic checkpoint flush -> exit 0):
./core0_lab/sidecar_forge/core0_donor_run.sh stop --box coding-1.5b
```
The morning curfew (`--until-hhmm 07:00`) automatically subtracts a 4-minute safety margin (`240s`), synchronizes all 4 GPUs cleanly at a step boundary, flushes an atomic `fsync`'d checkpoint (`trainer_state.pt` + SHA-256 `metadata.json`), and exits `0`. Next night's launch automatically resumes from the exact step, optimizer state, shard cursor, and RNG state!

---

## 5. Step 3 — Nightly Auto-Schedule (7–8h Overnight Runs)

### Option A: Simple User `crontab -e` (23:00 → 07:00)
```cron
# Start Box #1 every night at 23:00; automatically flushes & exits before 07:00
0 23 * * * /home/donor/core0/core0_lab/sidecar_forge/core0_donor_run.sh start --box coding-1.5b --gpus 4 --until-hhmm 07:00 --timezone America/New_York --trunk-checkpoint /data/core0_500m_latest --shard-dir /data/shards/coding --neg-anchor-dir /data/shards/core0_neg_anchor --output-dir /data/core0_sidecars >> /data/core0_sidecars/cron.log 2>&1
```

### Option B: `systemd` User Timer (`~/.config/systemd/user/core0-donor.timer`)
```ini
[Unit]
Description=Core 0 Nightly Sidecar Pack-Forge (23:00 start)

[Timer]
OnCalendar=*-*-* 23:00:00
Persistent=false

[Install]
WantedBy=timers.target
```

---

## 6. Optional Single-Repo HuggingFace Sync (`HF_TOKEN`)

To upload completed `.omnipack` exports automatically to a single HuggingFace repo:
1. Create a **fine-grained HF token** with **Write** permission restricted strictly to **one single repo** (e.g., `your-handle/core0-sidecars`).
2. Export `HF_TOKEN` in your shell environment (never pass tokens as CLI flags!) and add `--hf-upload-repo`:

```bash
export HF_TOKEN="hf_your_single_repo_write_token"
./core0_lab/sidecar_forge/core0_donor_run.sh start \
    --box coding-1.5b \
    --gpus 4 \
    --until-hhmm 07:00 \
    --hf-upload-repo your-handle/core0-sidecars \
    --trunk-checkpoint /data/core0_500m_latest \
    --shard-dir /data/shards/coding \
    --neg-anchor-dir /data/shards/core0_neg_anchor \
    --output-dir /data/core0_sidecars
```

---

## 7. Safety & Hygiene Built In
- **Zero core-dump disk bombs:** `--ulimit core=0:0` enforced automatically; pre-launch guard aborts if disk usage `>= 85%`.
- **Non-root container:** Runs as your own UID:GID with `--security-opt no-new-privileges:true` and read-only mounts for the repo, frozen trunk, and shards.
- **Portable:** The exact same script auto-detects **AMD ROCm (`2× R9700 gfx1201`)** when `/dev/kfd` is present (enforcing `HSA_ENABLE_COREDUMP=0` and `num_alloc_retries == 0` automatically on ROCm while keeping NVIDIA CUDA 100% clean).
