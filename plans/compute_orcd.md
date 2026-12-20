# Compute: running P4 experiments on MIT ORCD (Engaging)

*Drafted 2026-12-20. Status: proposal; nothing set up or submitted.*

## TL;DR
- **Recommendation:** don't revive the old `edullm` CLI. Run P4 jobs on ORCD directly with plain `sbatch`, reusing the old CLI's job template and setup recipe. For a few dozen single-GPU jobs this takes about a day of setup. Restoring the CLI would mean bringing back about 28k lines plus its GitHub Actions, Slack and operator-roster workflow.
- **Why not AWS:** no allocation; re-provisioning takes longer.
- **Hardware fits.** `mit_normal_gpu` has 53 L40S nodes (4 × 44 GB per node) and H200 nodes (ORCD docs, page dated 2025-08-05). A 300M full fine-tune with AdamW fits comfortably on one L40S.
- **Main constraint:** the old design notes record a **6-hour job limit and 2 GPUs per user** on `mit_normal_gpu`. This is from mid-2026 and unverified now; check with `sacctmgr show qos` on the cluster. Jobs must checkpoint and resume, which the spacing runner already supports.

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
