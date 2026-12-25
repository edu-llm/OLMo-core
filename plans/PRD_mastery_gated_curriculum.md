# PRD: Controlled experiments on mastery-gated curriculum training

*Owner: P4 mastery-gating subteam · Drafted 2026-10-04 · Revised 2026-12-24 · Status: design for team review, not a preregistration or authorization to build or run*
*Builds on: [P4_final_report.md](../paper/source/P4_final_report.md) (Test 03), the mock review in [research/notes/10_final_report_methods_review.md](../research/notes/10_final_report_methods_review.md) §B2, the literature in [research/notes/08_mastery_curriculum.md](../research/notes/08_mastery_curriculum.md), and the code check in [methods_verification.md](../research/methods_verification.md) Part III.*

## TL;DR

- **Question:** Does switching to harder examples when this particular model is ready improve accuracy at a fixed training budget? Compare against a tuned timetable, another model's timetable and a shuffle of the very same examples.
- **Scope:** one from-scratch decoder (target ~85M), one synthetic variable-chain task, nine schedules. A no-replay clock completes the replay comparison. A deepest-only arm tests whether easier supervision helps. The summer numbers cannot be verified and are not results of this protocol.
- **Primary outcome:** mean held-out accuracy across six depths on familiar-format items. Novel names, additional distractors and longer chains are separate tests. No calibration on the final exam.
- **Status:** every threshold, budget and sample size below is a proposal until frozen. Implementation and experiments require separate approval. No cost or publication outcome is guaranteed.

## 0. Scope and evidence

This integrated protocol replaces the October plan and December 20 amendment, including the older arm counts, decision rules and cost estimates. The [code audit, Part III](../research/methods_verification.md) recovered no reproducible package for the two summer pilots. The report's planned seed count is not evidence of completed replicates. Without seed-level outputs one cannot label a six-point gap either reliable or “within noise”.

Kohli et al. (2026) already used a held-out accuracy threshold and continued training on earlier hops. Wang et al. (2025) studied a specific permutation-composition problem; their bounds do not establish prerequisites in our generator. Ding & Ye (2026) adapt the mixture using transfer across difficulty levels (§6). Our proposed comparison is narrower: does **matching a schedule to the learner that generated it** matter, and how much can ordering alone explain? This is not a priority claim.

## 1. Task and checks for shortcuts

### 1.1 T1: variable chains

Proposed fixed-length design: each prompt contains two independent chains, each with one root and six directed edges. Each root is a digit. Each edge defines `child = (parent + offset) mod 10`, with a single digit offset. Names are unique within the prompt. Sample roots and offsets uniformly; permute definition order, names and the choice of queried chain independently of the label. Query one node at depth `k = 1,…,6` (number of edges from its root). The answer is one digit. For example, `5 + 3 + 2 + 7` yields `7` **modulo 10**, not under ordinary addition.

Every depth has the same number of definitions. The unqueried chain and irrelevant descendants prevent “sum all constants” from being a general solution. All schedules see deep *definitions*; depth refers to the supervised query, not whether a long path is visible. Deeper queries use more relevant definitions, so depth is not an isolated difficulty factor. Easier supervision may help without being logically necessary.

Use fixed-width identifiers composed of familiar, separately tokenized symbols, fixed punctuation and one target token. Verify equal token counts across depths and identifiers; record the actual vocabulary and parameter count. No atomic test-only embeddings. Check context fit including the longest diagnostic. Supervise only the answer, with the same termination rule in every arm. Score greedy exact match; malformed answers count as incorrect.

### 1.2 Validation before freezing the generator

- Check acyclicity, unique definitions, depth, answer balance, source position, query location and token lengths. Compare an independent graph traversal with the generator's construction-time solution. Audit answer predictability from names, position, individual constants and the sum of all constants against the 10% chance baseline.
- **Counterfactual pairs:** exchange the parents of two same-depth nodes on different chains so that the queried path changes but names, digit multiset, query, depth and length do not. Keep pairs whose gold digit changes. For example, with roots `a=1`, `b=4`, changing `c=a+2, d=b+5` to `c=b+2, d=a+5` changes `?c` from 3 to 6. Include the surrounding chains in both versions. Score both-correct and whether predictions change appropriately.
- **Invariance pairs:** consistently rename all variables, shuffle the definition order, or perturb only an irrelevant offset. Require unchanged gold; report both correctness and prediction agreement. Keep related pairs in one split. These are diagnostics, not extra independent training replicates.
- If a shortcut baseline succeeds systematically, the solver disagrees, or a split overlaps, repair on development data and repeat validation before freezing. Poor model performance on a valid diagnostic is a result, not grounds for exclusion or redesign after confirmation.

## 2. Four data roles and the exam firewall

Use separate seeded streams, immutable split manifests and distinct examples. Group by the graph with offsets, roots and query after canonical renaming and sorting, including equivalent chain swaps. Generic topology is intentionally shared. Reject cross-role duplicates and keep paired variants together. Partition the identifier vocabulary into familiar names A and disjoint new-name pools B (development) and C (confirmation), using the same underlying symbols.

| Role | Contents | Permitted use |
|---|---|---|
| Train | Fresh items from A, independent stream per queried depth | Gradient updates only |
| Gate probes G | Fresh held-out A items, standard distractors, indexed by seed, depth and look | Advancement only; never optimize on probe items |
| Development exam D | Independent examples mirroring every test condition; B for unfamiliar names | Generator calibration, tuning, variance planning and rehearsal on separate nonconfirmation seeds |
| Sealed exam E | New examples, C for unfamiliar names, answers withheld through training | Score frozen checkpoints offline only after all confirmation schedules, retries and exclusions are locked |

**Calibration:** use D, never E, to choose a budget at which `SHUF` scores 30–80% on the standard panel. Check per-depth floors and ceilings, ability to pass G on early depths, diversity of switch times and shortcut diagnostics. If no candidate is viable, revise the task or declare an estimation-only study before confirmation. A new random seed does not make reuse of E for tuning acceptable.

**Exam panels:** propose 1,024 independent base items per depth per panel per seed, shared across that seed's arms and checkpoints. Freeze counts after measuring cost on D. Use separate streams for the following:

1. **Primary:** familiar names, two chains, depths 1–6, fresh graphs and values.
2. **Names only:** replace A with C at otherwise standard difficulty.
3. **Distractors only:** add a third independent chain, keeping A and depths 1–6. This also changes context length; report it as a compound length/distractor shift.
4. **Combined:** new names and third chain.
5. **Extrapolation:** extend both chains to depth 8 and query depths 7–8. Include queries at depths 1–6 on equally long prompts as a length control. Report separately from the primary result.

Do not return E scores to the scheduler, tune checkpoints on E, or redesign the exam after seeing a result. If a leak occurs, document it and retire the affected split from confirmation.

## 3. Schedules and what each comparison identifies

### 3.1 Shared accounting

Use the same initialization, optimizer state, training budget `B` in non-padding tokens, update count, batch size, warmup and constant post-warmup LR within each seed. Start from a 12-layer, width-768 decoder proposal; verify model size and memory rather than assuming them. Choose a multiple of 100 complete updates so that 2%, 10% and 25% fall on update boundaries. Fix batch size divisible by four. Every training example has identical supervised and total token counts by construction.

Each depth has a deterministic data stream: the i-th example at depth k is identical across schedules within seed. Different allocations consume different prefixes. Only the exact-shuffle control must see the same complete multiset as its gate. Log update, frontier, depth, example ID, non-padding and supervised tokens, and replay slots. Account separately for protocol-specific probe cost and common offline evaluation. Equal training tokens do not imply equal wall time.

`+R` means **new examples of previously unlocked depths**, not repeating old records. From the second stage onward reserve exactly 25% of each batch for prior depths, distributed by a seeded balanced rotation, and use the rest for the frontier. At depth one use 100% frontier. Keep this rule fixed for the gate and both clocks. Different transition times can change cumulative replay dose; report it. At the last depth continue the same policy to `B`.

### 3.2 Nine core schedules

| Arm | Construction | Interpretation |
|---|---|---|
| `GATE+R` | Advance on the model's own G scores (§4); replay as above. | Adaptive policy of interest |
| `CLOCK-T+R` | Fixed stage quotas chosen on D, same replay rule. | Deployable tuned alternative; timing and allocation can differ |
| `CLOCK-Y+R` | Follow another seed's `GATE+R` frontier and per-slot depth tape, including stalls. | Does a timetable work better on the model that generated it? |
| `SHUF-MM` | Shuffle the exact training records from this seed's `GATE+R` (§3.4). | Does order matter conditional on the realized allocation? |
| `GATE` | Same threshold and probe rule as `GATE+R`, no replay; compute its own switches. | Effect of enabling replay in the adaptive policy |
| `CLOCK-T` | Same quotas as `CLOCK-T+R`, no replay. | Completes the gate/clock × replay/no-replay comparison |
| `SHUF` | Allocate equally to depths 1–6, then shuffle from step zero. | Broad uniform baseline |
| `MIX` | Half depth 1, half depth 6 throughout, randomized slots. | Fixed easy-plus-hard baseline |
| `DEEP` | Only depth-6 queries for the entire budget. | Tests utility of shallow supervision on depth 6, not necessity |

For `SHUF`, distribute any leftover slots in a frozen seed-specific order. For randomized orders, shuffle depth labels before drawing each stream's examples. No arm stops early. Record exposure by depth even when it is zero.

### 3.3 Why a “yoked clock”?

A yoke links two units. Here a donor model's progress sets the recipient model's clock. If A unlocks depth 3 at update 800, B's yoked run unlocks it at 800, whether B is ready or not. The clock is the scheduling rule; the yoked baseline is the model trained under that rule.

- Before viewing any scores, randomly partition independent seeds into **disjoint pairs** `(A,B)`. First record both gated schedules. Then run A on B's schedule and B on A's. Transfer only the depth and frontier tape, never weights, examples, answers or probe scores. Each recipient starts from its own original state and consumes its own streams. No donor reuse across pairs.
- The exchange preserves the pair's distribution of schedules and replay counts, not each recipient's allocation. For each depth report unlock fraction, censored switch times, fraction of differing frontier steps, and absolute donor/recipient timing differences when both unlock. If the two tapes coincide there is no timing contrast. Retain identical schedules and stalls in the analysis.
- **Same-seed replay is an implementation check only.** Replaying one's own tape with the same random streams should reproduce the trajectory. Isolate probe RNG and verify model and optimizer digests on deterministic hardware during rehearsal. A mismatch blocks confirmation until explained.
- Yoking can produce differences from donor/recipient mismatch (Church, 1964). Do not assume a fixed direction or treat a nonsignificant result as proof against adaptation. Interpret alongside the tuned clock, exact shuffle and observed variation in switching.

### 3.4 Exact mixture matching

After each `GATE+R` run, freeze its ordered example manifest. Uniformly permute its complete list of depth labels with a prespecified independent shuffle seed, then refill from the same ordered per-depth records. This preserves the realized count of every example, within-depth order, total updates, supervised tokens and per-depth token counts **for that seed**. Verify all invariants by ID and count before scoring. No replacement, pooled proportions, new examples or averaging across seeds.

This is an offline control that uses information from the completed run, not a deployable algorithm. It changes temporal order and batch composition together. A tie does not prove that allocation caused an advantage. A separately frozen mixture derived from development averages would answer a different deployment question.

## 4. Gate, tuning and failure handling

1. Start at depth 1. After each 2% of `B`, evaluate 256 fresh G items at the current frontier. Use the lower end of the two-sided 95% Wilson interval (`z=1.96`). Require it to meet `τ` at **two consecutive looks** on that depth. A failed look resets the streak. Advance by at most one depth on the following update and reset the streak. No advance at the terminal look. At depth 6 no further unlock is needed.
2. Record successes, sample size, bound, threshold, streak, decision and probe cost at every look. No probe reuse across looks. This is a policy heuristic, **not** a 95% guarantee over repeated testing. Before making an inferential mastery claim, specify a separate sequentially valid procedure and its error target. Measure post-unlock regressions on independent offline checkpoints.
3. If a gate stalls, stay at its frontier to `B`. Never force an unlock, change `τ`, discard the seed, or score only unlocked depths. Record unobserved unlocks as right-censored. A stall is a policy outcome, not infrastructure failure.
4. Tune on the same three development seeds using mean standard-panel D macro accuracy at `B`. Gate candidates: `τ ∈ {0.80, 0.90, 0.97}`. Clock candidates: six stage lengths proportional to `(1,1,1,1,1,1)`, `(1,2,3,4,5,6)` or `(6,5,4,3,2,1)`. Round cumulative boundaries to nearest whole update, ties up. Require nonempty stages. Use the first listed candidate on exact ties. Freeze both choices, including for their no-replay ablations.
5. Optional **policy optimization** study: cross each candidate list with `ρ ∈ {0.10, 0.25, 0.50}` using equal tuning budgets and batches divisible by 20. If policies select different replay rates, their difference is a whole-policy effect, not the matched-rule primary comparison. Do not pool it with the core.

## 5. Outcomes, inference and decision rules

### 5.1 Questions to preregister

`Y` is the unweighted mean of standard E exact-match percentages at depths 1–6 at budget `B`, including depths never unlocked. All differences below are percentage points. Freeze the practical margin `δ` (proposal: 3 points, roughly three more correct answers per hundred) based on the smallest benefit that warrants probe overhead, before sizing. Do not widen it to gain power.

- **H1, primary:** `GATE+R` exceeds **each** of `CLOCK-T+R`, `CLOCK-Y+R` and `SHUF-MM` by more than `δ` on Y. Test each paired difference against `≤δ` at one-sided α=.05. Require all three lower one-sided 95% bounds above `δ` (intersection–union test; Berger & Hsu, 1996). No Holm adjustment for that single conjunction. No claim of beating every baseline or isolating one mechanism.
- **H2, replay interaction:** `[Y(GATE+R) − Y(GATE)] − [Y(CLOCK-T+R) − Y(CLOCK-T)]`. The gate can change its unlock times in response to replay. This measures policy interaction, not replay at identical switches. Report depth 1–2 retention separately.
- **H3a–c, equivalence:** test the three prespecified differences from H1 separately within `±δ` by two one-sided tests (TOST). Specify the comparator in each conclusion: tuned clock (practical alternative), yoked clock (schedule portability under observed variation), or exact shuffle (order conditional on allocation). Do not select the “best” comparator after observing outcomes. If switching times barely vary, even precise equivalence to the yoked clock says little about learners with different needs.
- **H4, shallow supervision:** compare `MIX − DEEP` on depth-6 accuracy at `B`. An advantage supports including shallow queries at this budget. It does not prove all six depths are prerequisites. Show `SHUF`, gate and clock depth profiles for context.

Use Holm across five secondary tests (two-sided H2 and H4; the larger one-sided p-value for each of H3a–c). Report unadjusted 90% equivalence intervals and adjusted decisions. A failed H1 does not imply equivalence. Report separately how the gate compares to each control, with uncertainty, even if the conjunction fails.

### 5.2 Independent units and planning

- For every contrast, compute differences within seed, then average the two differences in each reciprocal donor pair. Use these **independent pair means** for t intervals and tests (`m−1` degrees of freedom for `m` pairs), not `2m` independent seeds, items or checkpoints. Report all seed values, two-sided 95% intervals and a pair-resampling sensitivity. Report the proportion of positive pair differences descriptively.
- Separate tuning, variance planning, rehearsal and confirmation seeds. Use at least six independent planning pairs with frozen settings on D. Estimate the SD of each primary pair difference conservatively using its one-sided 90% upper confidence bound under a normal approximation. Show sensitivity to larger SDs. Two rehearsal seeds alone do not justify sample size.
- Retain the proposed ceiling of 20 confirmation seeds (10 pairs) unless separately approved. Choose the smallest feasible number of pairs giving ≥80% power for **joint** H1 under a stated alternative (proposal: `2δ` on every contrast). A conservative rule requires each one-sided test to have power ≥`1−0.20/3`, bounding the chance of any failure without assuming independence. Report equivalence power at zero for each H3 test at the conservative first Holm threshold `.05/5`. If H1 is infeasible under the seed or cost ceiling, preregister estimation-only; do not promise a definitive null or add seeds after inspection.

### 5.3 Secondary trajectories

Freeze checkpoints every 10% of `B` including baseline, plus 25% and each unlock. Score them offline, never for training decisions. Show depth-specific changes from first unlock of the next depth to `B` where defined, with coverage. Report macro accuracy at 25%, 50% and 100%, normalized trapezoidal area under the common 10% grid, and first grid crossing of 80% depth-6 accuracy, censored at `B`. Show the fraction reaching target; never average only successful runs. Report equal-token and measured probe-inclusive cost curves separately. These are descriptive.

## 6. Optional follow-up: transfer versus readiness

[Ding & Ye (August 2026), §§4–6 and §9](https://arxiv.org/html/2608.17268v1) study transfer-aware dynamic curriculum sampling (TDCS). Their main LoRA comparisons use Curriculum, Random and Mix on Sudoku, iGSM and KodCode. They also examine harder-example adjustment and allocation weights. Their conclusion proposes broader optimization settings and scheduling methods. The questions below are **our extensions**, not findings or author promises. They do not expand the core without approval.

1. **Can a learned schedule be reused?** Highest priority. Compare online transfer-based sampling with reciprocal cross-seed replay of its exact depth tape, its own per-seed matched shuffle and a development-frozen clock. Use §3.3 pairing and §5.2 inference. Report both schedule divergence and accuracy per unit of compute. If replay transfers well, online measurement might be unnecessary in this regime. Test equivalence rather than inferring it from a null.
2. **When do readiness and transfer disagree?** At fixed checkpoints, use independent diagnostic examples to estimate `Re(i,j) = (g_i · g_j)/(g_i · g_i)` for target depth `i` and update depth `j` (their Eq. 6). Freeze parameter subset, averaging, replicate probe batches and a near-zero denominator rule on D. High probe accuracy at depth `k` need not imply that training on `k+1` preserves earlier skills. Compare predictions to observed held-out loss changes after matched short updates from identical checkpoints. Distinguish noisy first-order gradient alignment from actual AdamW updates.
3. **Does transfer predict delayed forgetting or just immediate progress?** Compare fixed versus transfer-weighted replay at equal total replay slots, holding unlock times fixed. Separately vary clustered versus spread review at matched per-depth counts and last exposure. Measure old-depth loss immediately and after a fixed shared interference stream. This connects curriculum timing to interleaving without changing the core gate.

Use diagnostic streams independent of E. Any probe of locked harder depths gives the controller additional information: budget and disclose it symmetrically, or keep it offline. A proxy that changes TDCS's update rule must be labeled as an adaptation, not a reproduction. Freeze one extension and its cost comparison before using fresh confirmation seeds.

## 7. Stages and acceptance criteria

**After approval only.** Use [ORCD planning guidance](compute_orcd.md). The earlier GPU-hour estimates did not price this design.

- **Phase 0:** validate generator, solver, disjointness, counters, deterministic same-seed replay, crossed donor tapes, gate stalls, token conservation and exact shuffles. Freeze model, tokenizer, optimizer, candidate budgets and selection rules. Benchmark complete arms including evaluation, checkpoint storage, restart and probe costs. Record actual parameters and hardware.
- **Development:** qualify T1 on D, tune both policies, plan variance and cost, then rehearse all nine arms on one additional donor pair. Budget `9 × 2m` confirmation runs separately from all development and optional work. Confirm checkpoint storage and offline scoring feasibility.
- **Before confirmation:** timestamp and hash the hypotheses, margins, analysis script, sample size, donor pairs, seed and split manifests, failure policy and enabled panels. A failed rehearsal requires documented repair and another independent check. No retrospective preregistration.
- **Confirmation:** archive schedules, raw decisions, per-depth tokens, model states, predictions, costs and scripted analyses. Retry only documented infrastructure failures from verified state or the identical seed. Preserve every attempt; no replacement of poorly performing learners. If a primary pair remains incomplete, report missingness and available estimates without a confirmatory claim. Release artifacts only after public-repo review.
- **Deferred:** T2 addition to multi-operand addition, alternate sizes (20M/300M), pretrained models, tuning replay rates, transfer-aware policies and natural domains each require a separate decision and protocol. No extrapolation to human learning, general LM pretraining or larger models from T1 alone.

## References

- Berger, R. L., & Hsu, J. C. (1996). Bioequivalence trials, intersection–union tests and equivalence confidence sets. *Statistical Science, 11*(4), 283–319. https://doi.org/10.1214/ss/1032280304
- Agarwal, R., Schwarzer, M., Castro, P. S., Courville, A. C., & Bellemare, M. G. (2021). Deep reinforcement learning at the edge of the statistical precipice. *Advances in Neural Information Processing Systems, 34*, 29304–29320. https://proceedings.neurips.cc/paper/2021/hash/f514cec81cb148559cf475e7426eed5e-Abstract.html
- Bloom, B. S. (1968). Learning for mastery. *Evaluation Comment, 1*(2), 1–12. https://eric.ed.gov/?id=ED053419
- Church, R. M. (1964). Systematic effect of random error in the yoked control design. *Psychological Bulletin, 62*(2), 122–131. https://doi.org/10.1037/h0042733
- Dehghani, M., Arnab, A., Beyer, L., Vaswani, A., & Tay, Y. (2022). The efficiency misnomer. In *International Conference on Learning Representations*. https://openreview.net/forum?id=iulEMLYh1uR
- Ding, Z., & Ye, Z. (2026). Understanding curriculum learning in large language models via cross-difficulty optimization dynamics. *arXiv preprint*, version 1, August 18. https://arxiv.org/abs/2608.17268v1
- Diehl Martinez, R., Goriely, Z., McGovern, H., Davis, C., Caines, A., Buttery, P., & Beinborn, L. (2023). CLIMB – Curriculum learning for infant-inspired model building. In *Proceedings of the BabyLM Challenge at CoNLL 2023* (pp. 112–127). https://doi.org/10.18653/v1/2023.conll-babylm.10
- Graves, A., Bellemare, M. G., Menick, J., Munos, R., & Kavukcuoglu, K. (2017). Automated curriculum learning for neural networks. In *Proceedings of the 34th International Conference on Machine Learning* (PMLR 70, pp. 1311–1320). https://proceedings.mlr.press/v70/graves17a.html
- Slavin, R. E. (1987). Mastery learning reconsidered. *Review of Educational Research, 57*(2), 175–213. https://doi.org/10.3102/00346543057002175
- Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics, 6*(2), 65–70. https://www.jstor.org/stable/4615733
- Kapoor, S., & Narayanan, A. (2023). Leakage and the reproducibility crisis in machine-learning-based science. *Patterns, 4*(9), Article 100804. https://doi.org/10.1016/j.patter.2023.100804
- Kohli, H., Parthasarathy, S., Sun, H., & Yao, Y. (2026). Loop, think, & generalize: Implicit reasoning in recurrent-depth transformers. In *Conference on Language Modeling (COLM 2026)*. https://arxiv.org/abs/2604.07822
- Kulik, C.-L. C., Kulik, J. A., & Bangert-Drowns, R. L. (1990). Effectiveness of mastery learning programs: A meta-analysis. *Review of Educational Research, 60*(2), 265–299. https://doi.org/10.3102/00346543060002265
- Lakens, D. (2022). Sample size justification. *Collabra: Psychology, 8*(1), Article 33267. https://doi.org/10.1525/collabra.33267
- Lee, N., Sreenivasan, K., Lee, J. D., Lee, K., & Papailiopoulos, D. (2024). Teaching arithmetic to small transformers. In *International Conference on Learning Representations*. https://openreview.net/forum?id=dsUB4bst9S
- Luo, K., Sun, Z., Wen, H., Shi, X., Cui, J., Dang, C., Lyu, K., & Chen, W. (2026). How learning rate decay wastes your best data in curriculum-based LLM pretraining. In *International Conference on Learning Representations*. https://openreview.net/forum?id=T5wkZJqzkz
- Matiisen, T., Oliver, A., Cohen, T., & Schulman, J. (2020). Teacher–student curriculum learning. *IEEE Transactions on Neural Networks and Learning Systems, 31*(9), 3732–3740. https://doi.org/10.1109/TNNLS.2019.2934906
- McLeish, S., Bansal, A., Stein, A., Jain, N., Kirchenbauer, J., Bartoldson, B. R., Kailkhura, B., Bhatele, A., Geiping, J., Schwarzschild, A., & Goldstein, T. (2024). Transformers can do arithmetic with the right embeddings. *Advances in Neural Information Processing Systems, 37*. https://arxiv.org/abs/2405.17399
- Nanda, N., Chan, L., Lieberum, T., Smith, J., & Steinhardt, J. (2023). Progress measures for grokking via mechanistic interpretability. In *International Conference on Learning Representations*. https://openreview.net/forum?id=9XFSbDPmdW
- Power, A., Burda, Y., Edwards, H., Babuschkin, I., & Misra, V. (2022). *Grokking: Generalization beyond overfitting on small algorithmic datasets* [Preprint]. arXiv. https://doi.org/10.48550/arXiv.2201.02177
- Robins, A. (1995). Catastrophic forgetting, rehearsal and pseudorehearsal. *Connection Science, 7*(2), 123–146. https://doi.org/10.1080/09540099550039318
- Rolnick, D., Ahuja, A., Schwarz, J., Lillicrap, T., & Wayne, G. (2019). Experience replay for continual learning. *Advances in Neural Information Processing Systems, 32*. https://proceedings.neurips.cc/paper/2019/hash/fa7cdfad1a5aaf8370ebeda47a1ff1c3-Abstract.html
- Wang, Z., Nichani, E., Bietti, A., Damian, A., Hsu, D., Lee, J. D., & Wu, D. (2025). Learning compositional functions with transformers from easy-to-hard data. In *Proceedings of the 38th Conference on Learning Theory* (PMLR 291, pp. 5632–5711). https://proceedings.mlr.press/v291/wang25a.html
- Warstadt, A., Mueller, A., Choshen, L., Wilcox, E., Zhuang, C., Ciro, J., Mosquera, R., Paranjabe, B., Williams, A., Linzen, T., & Cotterell, R. (2023). Findings of the BabyLM Challenge: Sample-efficient pretraining on developmentally plausible corpora. In *Proceedings of the BabyLM Challenge at CoNLL 2023* (pp. 1–34). https://doi.org/10.18653/v1/2023.conll-babylm.1
- Wu, X., Dyer, E., & Neyshabur, B. (2021). When do curricula work? In *International Conference on Learning Representations*. https://openreview.net/forum?id=tW4QEInpni
- Yang, Y., Jones, M., Mozer, M. C., & Ren, M. (2024). Reawakening knowledge: Anticipatory recovery from catastrophic interference via structured training. In *Advances in Neural Information Processing Systems 37*. https://openreview.net/forum?id=YSs1z5udBY
- Yao, Y., Du, Y., Zhu, D., Hahn, M., & Koller, A. (2025). Language models can learn implicit multi-hop reasoning, but only if they have lots of training data. In *Proceedings of the 2025 Conference on Empirical Methods in Natural Language Processing* (pp. 9684–9702). https://arxiv.org/abs/2505.17923
- Zaremba, W., & Sutskever, I. (2014). *Learning to execute* [Preprint]. arXiv. https://doi.org/10.48550/arXiv.1410.4615
- Zhang, Y., Backurs, A., Bubeck, S., Eldan, R., Gunasekar, S., & Wagner, T. (2022). *Unveiling transformers with LEGO: A synthetic reasoning task* [Preprint]. arXiv. https://doi.org/10.48550/arXiv.2206.04301
