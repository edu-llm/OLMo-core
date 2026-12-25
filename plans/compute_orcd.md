# Compute: running P4 experiments on MIT ORCD (Engaging)

*Drafted 2026-12-20. Revised 2026-12-24. Status: operating plan; no P4 pilot jobs submitted.*

## TL;DR
- **Recommendation:** don't revive the old `edullm` CLI. Run P4 jobs on ORCD directly with plain `sbatch`, reusing the old CLI's job template and setup recipe. For a few dozen single-GPU jobs this takes about a day of setup. Restoring the CLI would mean bringing back about 28k lines plus its GitHub Actions, Slack and operator-roster workflow.
- **Why not AWS:** no allocation; re-provisioning takes longer.
- **Candidate hardware.** ORCD docs dated 2025-08-05 list L40S and H200 nodes on `mit_normal_gpu`. Verify availability and measure memory at the actual sequence lengths, batch sizes and decoding settings. Parameter count alone does not establish fit.
- **Limits:** the [Slurm overview](https://orcd-docs.mit.edu/running-jobs/overview/) lists a base limit of 6 hours and 2 GPUs on `mit_normal_gpu`. Verify the active account limits before scheduling.
- **Required for each pilot:** log metrics to Weights & Biases (W&B) and save resumable checkpoints separately. A dashboard is not a backup.

## Returning operators

Previous use of the `edullm` CLI through SSH and Duo suggests an Engaging account was provisioned. Check existing access before repeating setup. Prior access does not establish current quotas or project authorization. Confirm that this work meets [ORCD acceptable use](https://orcd-docs.mit.edu/code-of-conduct/) before transferring data or submitting jobs; ask `orcd-help@mit.edu` if uncertain.

Use [OnDemand](https://orcd-ood.mit.edu) or `ssh USERNAME@orcd-login.mit.edu` with the operator's own MIT account. Check `sinfo -p mit_normal_gpu`, `squeue --me`, the account/QOS requirements and `~/orcd/.quota`. Verify available space and write access separately for Home, Scratch and Pool. The retired CLI and a notebook are not required.

## Pilot logging and checkpoints

This contract covers the four interleaving runs, two chain runs and two iGSM fine-tunes if approved. It does not change the existing spacing runner.

### W&B tracking

- **Destination:** confirm write access and team-only visibility for the proposed `eduLLM/p4-pilots` project before launch. Use a group per study and pilot batch, and a name containing schedule and seed. Authenticate privately on Engaging. Never put keys in Git, job arguments, logs or configs. Disable automatic code and console uploads; send only approved metadata and aggregate metrics. Keep prompts, generated solutions, sealed exam data, raw predictions and weights out of W&B by default.
- **Identity:** assign one stable run ID per schedule, not per Slurm job. Save it with the commit, config and data hashes, seed, model/tokenizer revisions, environment, hardware and attempt history in the run manifest. Store the W&B URL there when available. Only one process writes metrics. For online runs use `resume="never"` on creation and `resume="must"` with the saved ID on restart. A changed experiment gets a new ID.
- **Metrics:** record optimizer update, tokens, training loss, learning rate, throughput, peak memory and elapsed time. Log development scores at scheduled evaluations, plus separate probe, scoring and checkpoint costs. For interleaving, track per-rule exposure, acquisition and matched-delay retention before and after interference. For chains and iGSM, log per-level scores, review allocation, gate bound, streak, decisions and stalls. For iGSM, separate full-solution accuracy, final-answer accuracy, parsing errors and truncation.
- **Outages:** always write structured metrics locally, keyed by run, phase, update and evaluation event. Preserve unsynced W&B files. If starting offline, use a separate directory per attempt and sync only reviewed directories to the saved run ID in chronological order. Reconcile metrics against the local log and flag gaps or duplicates before sign-off. Do not rerun training just to repair a dashboard.

### Checkpoint storage and recovery

1. **Active state:** use `$HOME/orcd/scratch/p4/<run-id>/` for logs, caches and rolling recovery files. Save at completed optimizer updates, targeting at most 15 minutes between saves, on Slurm advance warning when possible, and at completion. Write to a temporary path, verify checksums, then atomically publish the checkpoint. Keep the previous verified copy until its replacement is safe.
2. **Resume contents:** save model weights, optimizer, LR scheduler, precision scaler if used, RNG states, update and token counters, per-stream cursors, schedule position, gate streak and probe cursor, pending evaluations and run manifest. For Qwen, save the LoRA weights and configuration plus the exact frozen base revision instead of duplicating the backbone. Preserve all training state needed to resume the adapters.
3. **Retained snapshots:** preserve the shared starting state once per study. For interleaving, keep the start of the shared review window, end of training before interference and end of interference. For chains, follow mastery §5.3. For iGSM, keep adapter snapshots at each advancement and completion. Deduplicate coincident milestones. Evaluation snapshots can omit optimizer state; label them separately from restart files.
4. **Backup:** copy verified milestones, latest resumable state, metrics, predictions and manifest to `$HOME/orcd/pool/p4/<run-id>/`. Neither Pool nor Scratch is backed up. Preserve a second verified copy of irreplaceable files in snapshot-backed Home if quota permits, or another approved backed-up location. Budget for temporary and backup copies. Before cleanup verify hashes and a restore; record locations and retention owner privately. No checkpoint uploads to GitHub or W&B Artifacts without separate approval.
5. **Acceptance:** before a pilot, test an interrupted restart on a short setup job. Reject mismatched manifests or incomplete saves. Verify the next batch, gate decision where applicable, counters and metrics against uninterrupted execution. Confirm team access to the W&B run, reconcile the last logged update with local records and reload the retained model or adapter. A W&B resume alone does not restore training state.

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
- ORCD access: https://orcd-docs.mit.edu/getting-started/
- W&B run recovery: https://docs.wandb.ai/models/runs/resuming and https://docs.wandb.ai/models/ref/cli/wandb-sync
- ORCD partitions: https://orcd-docs.mit.edu/running-jobs/available-resources/
- ORCD filesystems: https://orcd-docs.mit.edu/filesystems-file-transfer/filesystems/
- Old CLI and docs: `git show 78197c25:src/scripts/orcd/README.md`, `78197c25:docs/source/guides/edullm_engaging.rst`, and `7bd6d571^:docs/superpowers/specs/2026-07-22-orcd-job-pool-design.md` (GPU limits at lines 114–121).
