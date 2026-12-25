# Handoff for the next agent or teammate

## TL;DR
- **Project:** turn P4's learning-science-for-LM-training work into one shared paper with three directions: **spacing**, **interleaving** (blocked vs. interleaved skills) and **mastery-gated curricula**. Amy and Eric co-write it.
- **Read first:** [progress.md](progress.md) for status, the open checklist and dated history, then [README.md](README.md) for the folder map. If `HANDOFF_LOCAL.md` exists on your machine, read it next. It covers files that are deliberately not on GitHub.
- **Current state (2026-12-24):**
  - **Spacing:** run by Eric; results not yet on GitHub.
  - **Interleaving and mastery gating:** plans revised to reviewer standard; **nothing built or run. Do not start building until Amy says so.**
  - **Compute:** none running. The plan is MIT ORCD ([plans/compute_orcd.md](plans/compute_orcd.md)).

## Rules
1. **If it is not on GitHub, it is not done.** Unpushed results, or code that exists only in a report, count as not done.
2. **Don't rerun experiments a teammate already ran.** New experiments build on stored outputs and checkpoints.
3. **Commit and push to `p4-publication` after each major update.** But this repository (`edu-llm/OLMo-core`) is **public**. Never push unpublished results, a teammate's unreleased paper, or anything not already public without asking Amy. Anything already on GitHub is fine to push again.
4. **Never touch `original/`.** Don't edit `paper/source/` either; those are the team's originals and their Markdown copies.
5. **Paper prose:** follow the `scientific-writing` skill (`.claude/skills/`, local only):
   - no em-dashes and no hype;
   - claims no stronger than the evidence;
   - every number traceable;
   - `[CITE:]`/`[TODO:]`/`[CHECK:]` placeholders instead of guesses.

   Paper edits need Amy's go-ahead. Log every substantial paper edit in progress.md.
6. **Ignore all synthetic-student material.** It appears only in two untouched originals: Test 04 of the Final Report .docx, and one paragraph of `original/onepager/P4_onepager.html`.
7. **Citations about human spacing research** follow [research/notes/12_human_literature_citations.md](research/notes/12_human_literature_citations.md).
8. **Every Markdown file starts with a TL;DR.** Keep links relative.

## Where things are
| Need | Go to |
|---|---|
| Interleaving plan (revised 2026-12-20) | [plans/PRD_spacing_interleaving_reruns.md](plans/PRD_spacing_interleaving_reruns.md) Part 2 |
| Mastery-gating plan (revised 2026-12-20, §0 is binding) | [plans/PRD_mastery_gated_curriculum.md](plans/PRD_mastery_gated_curriculum.md) |
| Spacing plans and amendments (October; the spacing runner's design history) | Part 1 of the same PRD; `plans/spacing_*` |
| Spacing experiment code (FarmShare Slurm runner) | [experiments/spacing_rerun/](experiments/spacing_rerun/) |
| Compute plan (MIT ORCD, plain Slurm; the old `edullm` CLI is retired, last present at commit `78197c25`) | [plans/compute_orcd.md](plans/compute_orcd.md) |
| Literature and verified citations | [research/research.md](research/research.md), [research/notes/](research/notes/) (01 and 09: citation checks; 12: human-literature citation rules) |
| What the summer code did vs. what the reports claim | [research/methods_verification.md](research/methods_verification.md) |
| Team originals (never edit) | [original/](original/) |

## Next steps (only when Amy approves)
- **Interleaving, phase I0 (no compute):** low-similarity skill generator, Williams-square orders, cyclic, blocked and replay schedules, a skill-confusion classifier, evaluation every 16 updates, an interference skill, and CPU tests. Extend `generate_data.py`/`train_compare.py` from branch `p4/blocked-vs-interleaved` (commit `d6a71ab`).
- **Mastery gating, Phase 0 (no compute):** write the variable-chain generators (disjoint name sets for gate probes and the sealed exam), a Wilson-bound gate, the 7 core schedules, per-skill token logging, and CPU tests. No summer code exists.
- **Compute:** confirm ORCD access and the current `mit_normal_gpu` limits, then port the Slurm template ([compute_orcd.md](plans/compute_orcd.md)).

Work on a new branch per study. `main` is what's deployed; merge only with approval.
