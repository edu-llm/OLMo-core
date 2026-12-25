# P4 PRD: When mastery and transfer disagree

## TL;DR

A model passes the test for level 3. Its gradients suggest that practicing level 4 will hurt level 2. Should we change what it practices next? First check whether the warning predicts real damage. Then compare balanced, warning-directed and randomly targeted review from the same checkpoint.

**Status:** optional follow-up to [mastery gating](PRD_mastery_gated_curriculum.md) and [interleaving](PRD_spacing_interleaving_reruns.md), proposed 2026-12-24. The parent studies keep their original schedules and hypotheses. No build or run is authorized. All settings below are proposals to freeze on independent development data.

## 1. First priority: validate the warning

[Ding & Ye (2026), §§4–5 and §9](https://arxiv.org/html/2608.17268v1) estimate transfer between difficulty levels within a task. Their Eq. 6 defines `Re(i,j) = (g_i · g_j) / (g_i · g_i)`, where `g_i` is the gradient of mean loss on target `i` and `j` is the proposed training source. A negative value predicts that a small gradient-descent step on `j` increases loss on `i`. This is a local prediction, not a measure of mastery, a prerequisite edge or a guarantee about AdamW. The rules below are proposed adaptations, not a reproduction of TDCS.

- **Measure before acting.** At a frozen checkpoint, compute gradients on two independent panels per skill, without changing the model, optimizer, data order or training RNG. Use mean loss per supervised token and the same trainable parameters for all skills. Reserve separate streams for gradient estimates, actual updates, mastery checks and outcome scoring. Never use the sealed exam for scheduling.
- **Handle noisy estimates.** Freeze panel size, parameter subset, precision, a target gradient norm floor and a negative cutoff `−γ` on development data. Require both panels to fall below the cutoff for a warning. Flag small denominators and nonfinite estimates as unavailable, not zero transfer. Log both estimates, norms, sign agreement and coverage.
- **Check the prediction.** On disposable copies of the same model and optimizer state, take one real AdamW step on fresh `j` examples versus one on `i`. Measure the change from the untouched checkpoint in held-out `i` loss for both. Compare the predicted sign with actual harm from `j`, and report harm rates with and without warnings. Include non-warning decisions. Compare against a predictor using only prior accuracy, loss and recent loss change. Do not divide by an observed self-update near zero.

If gradients are unreliable or warnings are rare, report that result. Do not lower the threshold on confirmation data to manufacture disagreements.

## 2. Main experiment: does acting on disagreement improve retention?

Use the six-depth chain task and `GATE+R` from the mastery plan. A **disagreement** occurs when the normal two-look gate admits `k+1`, but training on `k+1` triggers a warning for at least one previously admitted depth `i ≤ k`. Probing a locked depth gives extra information. Keep it out of the original study and charge for it here.

1. **Choose one decision per seed.** Use the first disagreement with `2 ≤ k ≤ 5` and room for the full follow-up. At least two earlier depths are needed to change how review is allocated. If several trigger, select the most negative two-panel mean, breaking ties by depth. Log every eligible transition, stall, missing estimate and seed with no disagreement. Select before observing outcomes.
2. **Fork the checkpoint.** All three copies advance immediately and train for one window (2% of the training budget) with 75% new-depth examples and 25% review. The standard copy balances review across all prior depths. The responsive copy gives half the review slots to the flagged depth and spreads the remainder uniformly across **all** prior depths, including the flagged one. The random copy uses the same concentration rule but picks one prior depth uniformly at random, keeping chance matches. Freeze rounding. Match new-depth examples, total tokens, update count, starting optimizer state and replay positions. Only the allocation of review changes.
3. **Test persistence.** Pause further gate decisions. Give all copies one more window of identical fresh `k+1` batches, with no review and no overlapping records. Score the shared checkpoint before the fork and each copy after the intervention and after this shared window. This measures retention over a defined delay, not permanent learning.
4. **Primary outcome:** paired difference in flagged-depth exact-match accuracy after the shared window, responsive minus standard. Report macro accuracy over all prior depths, new-depth accuracy and overall accuracy alongside it. A gain on the protected skill at the expense of other skills is a tradeoff. Require prespecified noninferiority bounds on prior-depth macro and new-depth accuracy before recommending the rule.

**Does the warning pick the right skill?** Compare responsive versus random targeting on delayed macro accuracy across all prior depths. Scoring only the flagged depth would favor the policy that systematically gives it extra practice. A win on that depth alone does not establish that gradients chose better than chance.

The estimate applies to eligible disagreements, not all learners. Report how often the policy could act. If too few independent seeds qualify, give descriptive estimates only. This experiment tests *where to review*, not whether to delay advancement.

## 3. Recommended extension: compare three complete schedulers

Start from fresh paired seeds on the chain task. Unlike the checkpoint experiment, include every seed, including stalls and runs with no warnings. Compare:

- **Mastery (`GATE+R`):** advance on held-out readiness, reserving review for earlier depths.
- **Progress (`TRACK`):** favor streams whose training loss is changing most, without knowing their order.
- **Transfer:** use the same opaque streams, initial two uniform windows, update cadence and exploration floor as `TRACK`. For each source `j`, average the two-panel estimates of `Re(i,j)` over the other five targets, weighting targets equally. Clip each estimate to development-frozen limits before averaging. Convert source scores to sampling probabilities with a softmax, then mix in the uniform floor. Use uniform allocation for any window with an incomplete matrix and log the fallback.

Give each policy the same number of tuning candidates and development seeds. Freeze a transfer temperature grid in advance. Compare all three pairwise differences in six-depth macro accuracy at equal training tokens, then at a common compute cap. Charge each policy for its own probes, backward passes and scheduling work. Report retention, per-depth exposure and elapsed time. These comparisons evaluate whole policies; they cannot attribute a win to a single signal.

**Second dataset: iGSM.** Only after the [math feasibility screen](PRD_mastery_gated_curriculum.md#second-dataset-igsm) passes, test whether the three-policy comparison carries over to five operation bands. Fine-tune the same pretrained ~1.5B Qwen2.5 base checkpoint with LoRA in all arms. Preserve the qualified adapter configuration, worked-solution format and 20-window cadence. Measure gradients in the trainable adapter parameters only, not in the frozen backbone. For each source, average over the other four targets. Use separate template-disjoint panels with matched supervised-token budgets, logging solution lengths and problem counts. Validate the warning against actual updates again (§1). Use macro full-solution accuracy and the same probe-inclusive cost comparison. Keep this optional analysis separate from the gate-versus-clock test and from the chain results.

## 4. Recommended extension: can gradients predict when interleaving helps?

Use the four digit rules from the interleaving plan. Before schedules diverge, give each pair the same short, balanced warmup. Count it separately from the matched schedule budget. Measure all 12 directed cross-rule transfers at that shared checkpoint. Do not use gradients measured after one schedule has already changed the model to predict its own advantage.

- **Predictor:** fraction of directed pairs with replicated warnings. Require all 12 estimates for the primary prediction and report missing coverage. Compare against a baseline using post-warmup accuracy and assigned skill order. Include rule overlap only if testing multiple quartets, since it is constant for a fixed set.
- **Outcome:** within-bundle final macro accuracy difference between switching every batch (`INT`) and every 32 batches (`CYC-32`). Keep examples, per-rule order and total updates matched. Repeat the comparison descriptively with the shared final review (`CYC-32+R`) to check sensitivity to recency.
- **Test:** fit the baseline and gradient-augmented predictors on development bundles only. Freeze both and compare their mean absolute prediction errors on fresh bundles balanced over skill orders. Report the direction of the association without assuming conflict favors either schedule. If conflict barely varies, report insufficient variation. Claims about new rule sets require entire held-out quartets, not just new seeds.

This is a prediction study. Testing whether choosing the next skill by gradient score improves performance would require a separate scheduling intervention.

## 5. Decision rules and scope

Plan each study separately. Apply the [resource and time checks](compute_orcd.md#feasibility-before-a-training-sweep) to the gradient panels, optimizer-state copies and follow-up windows as well as training. If the expected number of eligible disagreements under the cap is too small, stop at the diagnostic study. Use independent seeds or order-balanced bundles as the units of replication, not checkpoints, probes or skill pairs. Preserve donor-pair clustering if reusing paired designs. Before confirmation, freeze the prediction models, outcome panels, practical margins, missing-data rules, seed count and compute ceiling. Size the fork study using development estimates of disagreement frequency and paired variance, with a fixed total seed budget and no outcome-dependent extensions.

Report paired effects with 95% intervals. Make the delayed responsive-versus-standard contrast primary for §2. Adjust secondary superiority tests within each study using Holm, including the three policy contrasts in §3. Report all planned comparisons even when the primary result is inconclusive. Keep diagnostic overhead separate from deployment costs and release only reviewed artifacts.

**Future work:** test delaying advancement instead of redirecting review, schedule reuse across learners, and transfer-weighted ordering at fixed per-skill exposure. These are separate questions, not additional ways to declare the main experiment successful.
