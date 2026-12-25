# Compute: running P4 experiments on MIT ORCD (Engaging)

*Drafted 2026-12-20. Status: proposal; nothing set up or submitted.*

## TL;DR
- **Recommendation:** don't revive the old `edullm` CLI. Run P4 jobs on ORCD directly with plain `sbatch`, reusing the old CLI's job template and setup recipe. For a few dozen single-GPU jobs this takes about a day of setup. Restoring the CLI would mean bringing back about 28k lines plus its GitHub Actions, Slack and operator-roster workflow.
- **Why not AWS:** no allocation; re-provisioning takes longer.
- **Candidate hardware.** ORCD docs dated 2025-08-05 list L40S and H200 nodes on `mit_normal_gpu`. Verify availability and measure memory at the actual sequence lengths, batch sizes and decoding settings. Parameter count alone does not establish fit.
- **Main constraint:** the old design notes record a **6-hour job limit and 2 GPUs per user** on `mit_normal_gpu`. This is from mid-2026 and unverified now; check with `sacctmgr show qos` on the cluster. Jobs must checkpoint and resume, which the spacing runner already supports.

## Feasibility before a training sweep

**Proposed order after approval:** [digit interleaving](PRD_spacing_interleaving_reruns.md#25-phases-and-acceptance) first, [variable chains](PRD_mastery_gated_curriculum.md#7-stages-and-acceptance-criteria) second, then [iGSM](PRD_mastery_gated_curriculum.md#second-dataset-igsm) with LoRA on pretrained Qwen2.5-1.5B. The [transfer study](PRD_transfer_aware_scheduling.md) needs separate evidence that the signal is measurable. These are independent decisions. Do not require a positive scientific result in one study to proceed with another.

**Pilot scope: one shared seed per study, one setting, no automatic expansion.** One run trains one schedule from its starting state. The interleaving pilot has four runs under one seed; stop and review there. If separately approved, chains need two runs and iGSM two fine-tunes. These counts exclude setup checks and are not GPU-hour estimates. No confirmation sample size is committed.

1. **Before a pilot:** confirm queue access, current GPU and wall-time limits, remaining storage and allocation. Set a pilot GPU-hour cap, full-study cap and completion date. If any is unknown, the schedule is unpriced. Reserve time for setup, queueing, analysis and retries.
2. **Before scaling:** time a complete representative run on the intended GPU, including data generation, probes, decoding, scoring, checkpoint writes and a restart. Record model size, trainable parameters, peak memory at the longest supported input and output, training tokens/s, generated tokens/s, bytes retained per run and observed queue waits. Check that individual jobs fit the wall limit or resume correctly. Verify held-out learning and the study's progression or stability criteria. Reject a configuration that fits in memory but cannot learn within budget.
3. **Price follow-ups only after the pilot:** sum `runs × GPUs per run × measured hours per run` separately by schedule for calibration, tuning, variance planning, rehearsal, confirmation and optional work. Include offline evaluation once and price failed starts separately. Compare a focused primary contrast with the full schedule set. One seed measures cost and feasibility, not between-seed variability or the number of replicates needed.
4. **Decision:** `GPU-hours / usable concurrent GPUs` is only a lower bound on elapsed hours. Also check the longest dependency chain (e.g. donor before replay), observed queue delays, storage and a conservative slower-throughput scenario. Record estimates and actuals per phase. If the projected work misses the cap or deadline, defer optional studies first. Revise the question or mark the study estimation-only before confirmation if the required independent runs cannot fit. No run is authorized by this checklist.

## What the old CLI was (from git history; removed from `main`)
- **Package:** `edullm` at `src/edullm/`, with ORCD scripts in `src/scripts/orcd/` and config in `config/edullm/`.
- **Where it lives in git:** deleted in commit `9c12efe3` (PR #28 `retire-orcd`, 2026-07-26; merge `958381f2`). The last tree that still contains it is `78197c25`. Read it with `git show 78197c25:<path>`. No retirement reason is recorded; inferred: the move to AWS.
- **Workflow:**
  1. A teammate pushed a commit and opened a GitHub Issue through a `/submit-edullm-job` skill.
  2. Actions assigned an operator from a roster and posted to Slack.
  3. The operator ran `edullm run`, which submitted one `sbatch` over SSH, and `edullm jobs`/`logs` tracked it.
- **Access:** each operator used their own ORCD account. SSH goes through a managed `Host orcd-login` (`orcd-login.mit.edu`) block with a ControlMaster socket, so password and Duo are entered once per hour.
- **Job template:** `-p mit_normal_gpu -G l40s:1 -c 4 --mem=64G --export=NONE`; activates `$HOME/venvs/edullm`; runs from a git checkout at a reviewed commit.
- **Environment setup** (`setup_env.sbatch`): `module load miniforge/24.3.0-0`; `uv pip install torch --torch-backend=cu128`; then install the repo.
- **Storage:** active work under `$HOME/orcd/scratch/edullm/` (a separate Scratch mount, not backed up); longer-lived data under `$HOME/orcd/pool/`.

## What breaks if revived as-is
- Hard-coded repo, operator roster, Slack webhook, the `eduLLM` W&B entity and allowed projects.
- Entrypoints restricted to two smoke scripts; a policy cap of 360 minutes and 2 GPUs.
- It depends on the GitHub Actions workflows that were also deleted.
- Not worth it for this scale: use only the template and setup recipe.

## Plan: plain-Slurm setup for the spacing runner
The spacing runner (`experiments/spacing_rerun/`, launcher `farmshare.sbatch`) needs no cloud credentials or W&B.
1. **Access:** confirm ORCD Engaging login (SSH + Duo) and GPU partition access for whoever runs jobs. Check the current limits: `sinfo -p mit_normal_gpu`, `sacctmgr show qos`, and whether an `--account` is required.
2. **Code:** a git checkout of the exact commit on ORCD (`$HOME/OLMo-core`), or a verified git bundle.
3. **Environment:** a venv built in a short `mit_normal` job: miniforge module, Python 3.11 or 3.12 (per the runner README), and the runner's pinned torch and requirements. Record `pip freeze` and the CUDA/driver versions.
4. **Port `farmshare.sbatch`** to an `orcd.sbatch`:
   - `--partition=mit_normal_gpu -G l40s:1`; drop `--qos=gpu` and `--exclude=wheat-01`;
   - `--time` at or below the partition limit (6 h if still true);
   - lower the runner's 20-hour self-stop to fit, and raise the cap of three attempts per output directory if a job needs more resumes;
   - keep the `USR1` early signal for checkpointing;
   - point `SPACING_ROOT`/`SPACING_VENV` at `$HOME/orcd/scratch/...`;
   - make the environment setup work with `--export=NONE`.
5. **Smoke test:** the runner's tiny-model CPU tests, then one short GPU job, then a duplicate-arm A/A check on ORCD.
6. **Storage:** keep checkpoints and raw outputs in Pool (or another persistent location), not only Scratch.

## Open questions
- **Reproducibility across clusters.** Bitwise equality with runs made elsewhere is likely only if the GPU type, CUDA/cuDNN, driver and torch versions all match. It is not guaranteed even then. Any experiment that pairs new ORCD runs with stored runs from another cluster must test this first.
- **Who runs jobs:** one operator, or everyone with their own account?
- **Interleaving and mastery-gating jobs** (not yet built) can use the same template.

## Sources
- ORCD partitions: https://orcd-docs.mit.edu/running-jobs/available-resources/
- ORCD filesystems: https://orcd-docs.mit.edu/filesystems-file-transfer/filesystems/
- Old CLI and docs: `git show 78197c25:src/scripts/orcd/README.md`, `78197c25:docs/source/guides/edullm_engaging.rst`, and `7bd6d571^:docs/superpowers/specs/2026-07-22-orcd-job-pool-design.md` (GPU limits at lines 114–121).
