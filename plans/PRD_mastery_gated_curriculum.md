# PRD: Controlled experiments on mastery-gated curriculum training

*Owner: P4 mastery-gating subteam · Drafted 2026-10-04 · Revised 2026-12-24 · Status: design for team review, not a preregistration or authorization to build or run*
*Builds on: [P4_final_report.md](../paper/source/P4_final_report.md) (Test 03), the mock review in [research/notes/10_final_report_methods_review.md](../research/notes/10_final_report_methods_review.md) §B2, the literature in [research/notes/08_mastery_curriculum.md](../research/notes/08_mastery_curriculum.md), and the code check in [methods_verification.md](../research/methods_verification.md) Part III.*

## TL;DR

- **Question:** Does switching to harder examples when this particular model is ready improve accuracy at a fixed training budget? Compare against a tuned timetable, another model's timetable and a shuffle of the very same examples.
- **Core:** one from-scratch decoder (target ~85M), one synthetic variable-chain task, ten proposed schedules. A graph-free adaptive policy tests whether the gate is competitive with a learner that also responds to progress. The summer pilots are motivation only, not required inputs.
- **Second dataset:** for iGSM math word problems, fine-tune a pretrained ~1.5B model with LoRA, specifically Qwen2.5-1.5B base (§6). Check competence, gate progression and runtime before comparing schedules. Keep these results separate from the from-scratch chain study.
- **Primary outcome:** mean held-out accuracy across six depths on familiar-format items. Novel names, additional distractors and longer chains are separate tests. No calibration on the final exam.
- **Status:** every threshold, budget and sample size below is a proposal until frozen. Implementation and experiments require separate approval. No cost or publication outcome is guaranteed.

## 0. Scope and evidence

This integrated protocol replaces the October plan and December 20 amendment, including the older arm counts, decision rules and cost estimates. The [code audit, Part III](../research/methods_verification.md) recovered no reproducible package for the two summer pilots. The report's planned seed count is not evidence of completed replicates. Without seed-level outputs one cannot label a six-point gap either reliable or “within noise”.

Kohli et al. (2026) already used a held-out accuracy threshold and continued training on earlier hops. Wang et al. (2025) studied a specific permutation-composition problem; their bounds do not establish prerequisites in our generator. Our question is whether **matching a schedule to the learner that generated it** matters, and how much ordering alone explains. Transfer-weighted sampling (§6) is optional, not the basis of the study.

### What would count as evidence?

- **Timing:** compare the gate to a tuned clock on the same proposed order. **Personalization:** exchange timetables between independent learners. **Ordering:** shuffle the exact examples. **Practical competitiveness:** compare with an adaptive policy that has no prerequisite graph. Beating a uniform shuffle alone cannot distinguish these explanations.
- **Structure:** the core gate and clock both assume shallow-to-deep progression. Neither comparison isolates the value of knowing a graph. A claim about prerequisite information requires the matched policy ablation in §6. A chain of six query depths is not evidence about the cost of discovering dependencies in a general corpus.
- **Efficiency:** distinguish unique examples, token presentations including repeats, and total compute to reach a fixed target. A lower bound on information needed for accurate prediction is not a lower bound on optimizer updates. Record what each policy knows, including labels, probe feedback, depth metadata and any prior ordering. Do not treat external supervision as free.
- **Publication:** plan this as a self-contained study. Base claims on the new registered runs, not historical summaries, a teammate's checkpoints or results of another P4 study. A combined paper would require a common testable prediction, not just a shared theme.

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
| Train | Fresh items from A, independent stream per queried depth | Gradient updates; `TRACK` also aggregates the losses from those updates |
| Gate probes G | Fresh held-out A items, standard distractors, indexed by seed, depth and look | Advancement only; never optimize on probe items |
| Development exam D | Independent examples mirroring every test condition; B for unfamiliar names | Generator calibration, tuning, variance planning and rehearsal on separate nonconfirmation seeds |
| Sealed exam E | New examples, C for unfamiliar names, answers withheld through training | Score frozen checkpoints offline only after all confirmation schedules, retries and exclusions are locked |

**Calibration:** use D, never E, to choose a budget at which `SHUF` scores 30–80% on the standard panel. Check per-depth floors and ceilings, ability to pass G on early depths, diversity of switch times and shortcut diagnostics. If no candidate is viable, revise the task or declare an estimation-only study before confirmation. A new random seed does not make reuse of E for tuning acceptable.

Check depth 1 separately and verify that at least one deeper query level is learnable on fresh examples. A good average can conceal chance performance on every longer chain. If early gates never open, diagnose one-step modular addition and variable lookup separately on D before scaling up. Neither success on digit permutations nor success on worked iGSM solutions establishes competence on answer-only chains.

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

### 3.2 Ten core schedules

| Arm | Construction | Interpretation |
|---|---|---|
| `GATE+R` | Advance on the model's own G scores (§4); replay as above. | Adaptive policy of interest |
| `CLOCK-T+R` | Fixed stage quotas chosen on D, same replay rule. | Deployable tuned alternative; timing and allocation can differ |
| `CLOCK-Y+R` | Follow another seed's `GATE+R` frontier and per-slot depth tape, including stalls. | Does a timetable work better on the model that generated it? |
| `SHUF-MM` | Shuffle the exact training records from this seed's `GATE+R` (§3.4). | Does order matter conditional on the realized allocation? |
| `TRACK` | Allocate by recent learning progress without a supplied order or hard exclusions (§3.5). | Practical graph-free alternative, not an optimal scheduler |
| `GATE` | Same threshold and probe rule as `GATE+R`, no replay; compute its own switches. | Effect of enabling replay in the adaptive policy |
| `CLOCK-T` | Same quotas as `CLOCK-T+R`, no replay. | Completes the gate/clock × replay/no-replay comparison |
| `SHUF` | Allocate equally to depths 1–6, then shuffle from step zero. | Broad uniform baseline |
| `MIX` | Half depth 1, half depth 6 throughout, randomized slots. | Fixed easy-plus-hard baseline |
| `DEEP` | Only depth-6 queries for the entire budget. | Tests utility of shallow supervision on depth 6, not necessity |

For `SHUF`, distribute any leftover slots in a frozen seed-specific order. For randomized orders, shuffle depth labels before drawing each stream's examples. No arm stops early. Record exposure by depth even when it is zero.

### 3.3 Why a “yoked clock”?

A yoke links two units. Here a donor model's progress sets the recipient model's clock. If A unlocks depth 3 at update 800, B's yoked run unlocks it at 800, whether B is ready or not. The clock is the scheduling rule; the yoked baseline is the model trained under that rule.

- Before viewing any scores, randomly partition independent seeds into **disjoint pairs** `(A,B)`. Within each pair, use the same replay-slot rotation indexed by frontier and update so that identical switch times produce identical depth tapes. Keep model, training and probe seeds independent across partners. First record both gated schedules. Then run A on B's schedule and B on A's. Transfer only the depth and frontier tape, never weights, examples, answers or probe scores. Each recipient starts from its own original state and consumes its own streams. No donor reuse across pairs.
- The exchange preserves the pair's distribution of schedules and replay counts, not each recipient's allocation. For each depth report unlock fraction, censored switch times, fraction of differing frontier steps, and absolute donor/recipient timing differences when both unlock. If the two tapes coincide there is no timing contrast. Retain identical schedules and stalls in the analysis.
- **Same-seed replay is an implementation check only.** Replaying one's own tape with the same random streams should reproduce the trajectory. Isolate probe RNG and verify model and optimizer digests on deterministic hardware during rehearsal. A mismatch blocks confirmation until explained.
- Yoking can produce differences from donor/recipient mismatch (Church, 1964). Do not assume a fixed direction or treat a nonsignificant result as proof against adaptation. Interpret alongside the tuned clock, exact shuffle and observed variation in switching.

### 3.4 Exact mixture matching

After each `GATE+R` run, freeze its ordered example manifest. Uniformly permute its complete list of depth labels with a prespecified independent shuffle seed, then refill from the same ordered per-depth records. This preserves the realized count of every example, within-depth order, total updates, supervised tokens and per-depth token counts **for that seed**. Verify all invariants by ID and count before scoring. No replacement, pooled proportions, new examples or averaging across seeds.

This is an offline control that uses information from the completed run, not a deployable algorithm. It changes temporal order and batch composition together. A tie does not prove that allocation caused an advantage. A separately frozen mixture derived from development averages would answer a different deployment question.

### 3.5 Graph-free progress tracker

`TRACK` receives six opaque stream IDs and the losses on examples it actually trains on. Randomize the ID-to-depth mapping per seed. The scheduler cannot use numeric depth, prerequisite edges, unseen labels, G, D or E at runtime. It knows the task partition, so this is not unsupervised discovery of skills. The model receives the same prompts as in every other arm.

1. Split training into the same 50 equal update windows as the gate. Use a balanced mixture for the first two. For each stream, compute mean pre-update answer loss on its training examples in each window. Log sample counts. A moving training loss is a cheap signal, not a held-out mastery measurement.
2. For window `t+1`, set `s_k = |L(k,t) − L(k,t−1)|`. Absolute change lets either improvement or regression attract training. Allocate probability `ε/6 + (1−ε) s_k / sum(s)` to stream `k`, or uniform if all scores vanish. Reserve at least one example per stream per window by choosing a window large enough that the minimum expected quota is ≥1. Use largest-remainder rounding with seeded ties, shuffle the labels within the window, and consume each stream in order. No full-data rescoring.
3. Tune `ε ∈ {0.10, 0.25, 0.50}` under the same development rule as §4. Report realized proportions, fluctuations, stream starvation checks and scheduler overhead. If progress is mostly measurement noise, show this rather than changing the rule after seeing confirmation scores.

This is a specific progress-based comparator inspired by Graves et al. (2017) and Matiisen et al. (2020), not a reproduction of either algorithm. It differs from `GATE+R` in the signal, allocation and access constraints. H5 compares the whole policies. Do not attribute a difference solely to a prerequisite graph.

## 4. Gate, tuning and failure handling

1. Start at depth 1. After each 2% of `B`, evaluate 256 fresh G items at the current frontier. Use the lower end of the two-sided 95% Wilson interval (`z=1.96`). Require it to meet `τ` at **two consecutive looks** on that depth. A failed look resets the streak. Advance by at most one depth on the following update and reset the streak. No advance at the terminal look. At depth 6 no further unlock is needed.
2. Record successes, sample size, bound, threshold, streak, decision and probe cost at every look. No probe reuse across looks. This is a policy heuristic, **not** a 95% guarantee over repeated testing. Before making an inferential mastery claim, specify a separate sequentially valid procedure and its error target. Measure post-unlock regressions on independent offline checkpoints.
3. If a gate stalls, stay at its frontier to `B`. Never force an unlock, change `τ`, discard the seed, or score only unlocked depths. Record unobserved unlocks as right-censored. A stall is a policy outcome, not infrastructure failure.
4. Tune `GATE+R`, `CLOCK-T+R` and `TRACK` on the same three development seeds using mean standard-panel D macro accuracy at `B`. Gate candidates: `τ ∈ {0.80, 0.90, 0.97}`. Clock candidates: six stage lengths proportional to `(1,1,1,1,1,1)`, `(1,2,3,4,5,6)` or `(6,5,4,3,2,1)`. Round cumulative boundaries to nearest whole update, ties up. Require nonempty stages. Use §3.5 for tracker candidates. Use the first listed candidate on exact ties. Freeze all choices; the no-replay ablations inherit the corresponding gate and clock settings.
5. Optional **policy optimization** study: cross the gate and clock candidate lists with replay rates `ρ ∈ {0.10, 0.25, 0.50}` using equal tuning budgets and batches divisible by 20. If policies select different replay rates, their difference is a whole-policy effect, not the matched-rule primary comparison. Do not pool it with the core.

## 5. Outcomes, inference and decision rules

### 5.1 Questions to preregister

`Y` is the unweighted mean of standard E exact-match percentages at depths 1–6 at budget `B`, including depths never unlocked. All differences below are percentage points. Freeze the practical margin `δ` (proposal: 3 points, roughly three more correct answers per hundred) based on the smallest benefit that warrants probe overhead, before sizing. Do not widen it to gain power.

- **H1, primary:** `GATE+R` exceeds **each** of `CLOCK-T+R`, `CLOCK-Y+R` and `SHUF-MM` by more than `δ` on Y. Test each paired difference against `≤δ` at one-sided α=.05. Require all three lower one-sided 95% bounds above `δ` (intersection–union test; Berger & Hsu, 1996). No Holm adjustment for that single conjunction. No claim of beating every baseline or isolating one mechanism.
- **H2, replay interaction:** `[Y(GATE+R) − Y(GATE)] − [Y(CLOCK-T+R) − Y(CLOCK-T)]`. The gate can change its unlock times in response to replay. This measures policy interaction, not replay at identical switches. Report depth 1–2 retention separately.
- **H3a–c, equivalence:** test the three prespecified differences from H1 separately within `±δ` by two one-sided tests (TOST). Specify the comparator in each conclusion: tuned clock (practical alternative), yoked clock (schedule portability under observed variation), or exact shuffle (order conditional on allocation). Do not select the “best” comparator after observing outcomes. If switching times barely vary, even precise equivalence to the yoked clock says little about learners with different needs.
- **H4, shallow supervision:** compare `MIX − DEEP` on depth-6 accuracy at `B`. An advantage supports including shallow queries at this budget. It does not prove all six depths are prerequisites. Show `SHUF`, gate and clock depth profiles for context.
- **H5, adaptive alternative:** `Y(GATE+R) − Y(TRACK)` at the same training-token budget. Report the separate cost comparison in §5.4 even when the accuracy contrast is positive. H1 can pass while `TRACK` matches or beats the gate. In that case restrict H1 to its named controls; no general advantage over adaptive scheduling follows.

Use Holm across six secondary tests (two-sided H2, H4 and H5; the larger one-sided p-value for each of H3a–c). Report unadjusted 90% equivalence intervals and adjusted decisions. A failed H1 does not imply equivalence. Report separately how the gate compares to each control, with uncertainty, even if the conjunction fails.

### 5.2 Independent units and planning

**Pilot limit:** one shared development seed and one setting per task. The tuning grid, cross-seed yoking, variance estimation and tests are deferred. Report raw results and feasibility only. Two schedules sharing one seed do not provide two independent replicates.

- For every contrast, compute differences within seed, then average the two differences in each reciprocal donor pair. Use these **independent pair means** for t intervals and tests (`m−1` degrees of freedom for `m` pairs), not `2m` independent seeds, items or checkpoints. Report all seed values, two-sided 95% intervals and a pair-resampling sensitivity. Report the proportion of positive pair differences descriptively.
- Separate any future tuning, variance planning, rehearsal and confirmation seeds. No replication count is fixed. Price a gate-versus-clock comparison separately from the full design. Use independent planning data or a justified range of paired SDs, not variation across test items on one seed.
- If pursuing **joint** H1, assess whether the budget supports ≥80% power under a stated alternative (proposal: `2δ` on every contrast). A conservative rule requires each one-sided test to have power ≥`1−0.20/3`, bounding the chance of any failure without assuming independence. Report equivalence power at zero for each H3 test at the conservative first Holm threshold `.05/6`. If infeasible, narrow the question or preregister estimation-only before confirmation.

### 5.3 Secondary trajectories

Freeze checkpoints every 10% of `B` including baseline, plus 25% and each unlock. Score them offline, never for training decisions. Show depth-specific changes from first unlock of the next depth to `B` where defined, with coverage. Report macro accuracy at 25%, 50% and 100%, normalized trapezoidal area under the common 10% grid, and first grid crossing of 80% depth-6 accuracy, censored at `B`. Show the fraction reaching target; never average only successful runs. Report equal-token and measured probe-inclusive cost curves separately. These are descriptive.

### 5.4 Cost and gate reliability

**Charge costs to their users.** Keep the equal-token primary endpoint. Separately record cumulative training FLOPs, controller and probe FLOPs, GPU time and end-to-end time on matched hardware. Charge held-out forward passes to the arm requesting them, and loss collection, sampling and synchronization to the tracker. Report common offline audits separately. Record one-time design, tuning and graph construction costs separately from recurring costs; show both a single use and reuse across a prespecified number of runs. `CLOCK-Y+R` and `SHUF-MM` require a donor run and are not zero-cost ways to discover a schedule.

**Proposed descriptive efficiency endpoint:** freeze a common macro-accuracy target on D before confirmation, plus a common recurring FLOP cap no higher than the smallest planned total across deployable arms. For `GATE+R`, `CLOCK-T+R`, `SHUF` and `TRACK`, report accuracy at the last 10% grid checkpoint within the cap and its actual cost. Also find the first two consecutive grid evaluations above target and charge through the second. Report the fraction succeeding by the cap and mean capped cost (nonattainers charged the cap). Use all seeds; report shortfalls in realized coverage rather than extrapolating. Distinguish offline cost-to-target estimates from deployable stopping rules, which would need paid monitoring. No speedup claim from accuracy at `B` alone.

**Separate measurement noise from actual change.** At each common checkpoint after training, score two independent nonoverlapping panels of 256 items per depth, drawn from a reserved diagnostic partition of E and fixed across checkpoints. Apply the single-look gate criterion to both. Report same-checkpoint panel disagreement separately from consecutive-checkpoint flips on the same panel, stratified by distance to threshold. Show signed score changes, both directions of crossing and all depths, including those that never pass. A threshold flip is not proof that the previous decision was wrong. The two-look policy is evaluated from its actual G decision log. Keep all diagnostic scores offline.

## 6. Research priorities

### Core study

The ten schedules, exact shuffle, reciprocal yoking, gate stability and cost accounting above stand alone. No transfer matrix, inherited pilot or separate spacing paper is necessary.

### Second dataset: iGSM

**Model decision:** fine-tune [Qwen/Qwen2.5-1.5B base](https://huggingface.co/Qwen/Qwen2.5-1.5B) (1.54B pretrained parameters) with LoRA for every iGSM schedule, including any transfer follow-up. No small-model pretraining run is required. Pin the checkpoint and tokenizer revisions, prompt format, adapter targets, rank, scaling, dropout, precision and decoding limits before comparing schedules. Match starting adapter weights within seed. Report total and trainable parameters separately.

**Question:** does advancing on measured readiness outperform a tuned timetable on generated math word problems? This tests post-training. Compared with T1, the model, initialization, task and supervision all change. Do not pool results or attribute a difference between studies to model size alone.

**Why screen the model first?** [Ye et al., §§2–3, §6 and Appendix F](https://arxiv.org/html/2407.20311v1) trained a 12-layer, width-768 GPT-2-style model with rotary embeddings on worked solutions. Their iGSM-med recipe used `100,000 × 512 × 768 ≈ 39.3 billion` training token positions. That is a demonstrated budget, not a minimum. [Puduppully et al., Appendices B–C](https://arxiv.org/abs/2609.38107) report strong in-distribution performance with a 124M model under a similar recipe, but show that correct answers can hide invalid solutions. [Ding & Ye, §6 and Table 3](https://arxiv.org/html/2608.17268v1) instead fine-tuned Qwen2.5-1.5B with LoRA. None establishes what a short, randomly initialized OLMo run can learn.

**Data and scoring.** Use the [pinned iGSM generator](https://github.com/facebookresearch/iGSM/tree/a1ed1d04600add811beb08b58d9912ed30999642) with the medium instance cap (`ip ≤ 20`), arithmetic modulo 23 and question after problem. Group by actual required solution operations (`op`), not prompt length or number of digits. Propose five bands: 1–3, 4–6, 7–9, 10–12 and 13–15. These are our bins, not a claim to reproduce the August paper. Check realized counts, template diversity, lengths, answer frequencies and empirical difficulty by band on D. Operation count is not proof of a prerequisite.

- Assign entire canonical solution templates to train, G, D or E before sampling instances. Keep rewordings and related queries together. Verify enough distinct templates in every band, especially the easiest. If the split is infeasible, revise bands on D before freezing. Reserve independent templates for transfer probes if enabled.
- Supervise the worked solution and final answer, masking the prompt. At evaluation supply only the problem and question. Use greedy decoding and verify arithmetic, dependencies and the final answer. Use **fully correct solution rate** for the gate and primary score. Also report answer-only accuracy, always-zero and train-majority baselines, parse failures, truncation and correct answers with invalid solutions. Count malformed generations as failures. Validate the checker on equivalent valid derivations and deliberately wrong steps.

**Feasibility decision, before comparing policies.** Apply the [resource and time checks](compute_orcd.md#feasibility-before-a-training-sweep). Fix one token budget and adapter configuration before the pilot.

1. **Check fit and cost first.** Score the untouched checkpoint on D. Verify the model can fit a tiny worked-solution set, then time training, greedy generation and verification on representative and longest allowed examples. Measure peak memory for both training and decoding. Check for truncated solutions and invalid parses before interpreting accuracy. Stop if the projected study exceeds its budget.
2. **Limit the cost of checking mastery.** Unlike T1, propose 64 fresh solutions every 5% of the token budget, at most 20 looks or 1,280 generations per gated run, excluding offline evaluation. Stop checking at the final band. Use §4's two consecutive Wilson lower bounds, with `τ = 0.80` for development. A perfect 64/64 has a lower bound of about 0.943, so the T1 candidate 0.97 is unreachable. Use `{0.70, 0.75, 0.80}` for later tuning. Check decision stability on D and include the measured generation time in the feasibility decision.
3. **One seed, two fine-tunes, then stop.** Compare the uniform mixture and `GATE+R` from the same start. Look for 30–80% macro full-solution accuracy under uniform sampling, ≥20% on at least one band beyond the first two, and advancement past both initial bands under gating. These are diagnostic targets, not evidence of repeatability.
4. **Review before any further runs.** Report cost, learning curves and stalls. Separate formatting and scoring failures from incorrect arithmetic. Another setting, seed or policy comparison needs a separate decision regardless of the outcome.

**If qualified:** freeze the model, format, budget and five-band protocol. Compare `GATE+R` against `CLOCK-T+R` (primary), with `SHUF` and `TRACK` for context. Use equal, increasing (1:2:3:4:5) and decreasing (5:4:3:2:1) clock quotas. Adapt `TRACK` to five streams and 20 windows, keeping the first two uniform. Tune each adaptive policy and the clock independently on D with equal candidate budgets. Use fresh paired confirmation seeds, score the unweighted mean across all five bands including unreached ones, and report paired 95% intervals. Size on independent planning runs. This narrower comparison does not test T1's joint H1.

Unlike T1, longer solutions consume more tokens. Allocate stage and review quotas by non-padding tokens, not problem count. Use whole examples, freeze packing and a maximum budget discrepancy on D, and report actual tokens, supervised tokens, examples and updates per band. Include generated probe costs in the common compute comparison (§5.4). Freeze an independent analysis and cost plan before adding a transfer policy.

### Recommended extensions, in priority order

1. **What does restricting access add?** Compare unrestricted `TRACK` with the same scorer restricted to admitted streams. Use two opening rules (fixed clock or §4 probes) crossed with two orders (natural or one prespecified scramble). Round clock boundaries to whole windows and use the same quotas in both orders. Evaluate all depths on the same fresh probes each window in all arms; only the probe mask reads its current frontier score to decide admission. Apply §4 to stage position, not depth number. For `q` eligible streams, replace six by `q` in §3.5; sample uniformly among them while any has fewer than two windows of data. Report each masked-minus-unrestricted difference, gate-minus-clock by order and their interaction, stalls and coverage. This tests sensitivity to a supplied order, not whether that order is logically necessary. Report diagnostic probe costs separately from what each deployed policy needs.
2. **Does a softer gate preserve the benefit without starvation?** Compare strict exclusion with reserving 5% of all slots for not-yet-admitted depths, keeping replay slots unchanged and subtracting exploration from the frontier. Return those slots to the frontier after the last unlock. Use the same threshold, probe streams, budget and supplied order. Measure recovery from stalls alongside early-skill retention. This is a look-ahead intervention, not more replay.
3. **Can better preparation reduce the cost of learning arbitrary facts?** In a separate synthetic task, teach a reusable lookup format on disjoint practice entities, then assign fresh entities independent random digit labels. Compare a front-loaded versus distributed practice budget, ending practice before a matched target-fact block. Keep practice multiset, total pre-block updates, filler, target order, exposure counts and final lags identical. Use a common mixture of practice and filler with only their order changed. Score held-out query forms for trained entities after fixed exposure counts and include never-taught entities as a chance control. Compare the number of presentations needed for a prespecified accuracy, charging preparation too. This tests whether preparation changes uptake of unpredictable labels, not whether order creates information. A fixed-order effect would motivate a separate gate-versus-tracker test, not prove a gating advantage.

Freeze any chosen extension, independent seeds and error-control plan separately. These are not extra opportunities to rescue H1.

### Future work: transfer experiments

The [shared transfer study](PRD_transfer_aware_scheduling.md) first checks whether a gradient warning predicts harm. It then tests whether redirecting review when the gate says to advance improves delayed retention. A separate comparison evaluates mastery, progress and transfer as full scheduling policies.

[Ding & Ye (August 2026), §§4–6 and §9](https://arxiv.org/html/2608.17268v1) study transfer-aware dynamic curriculum sampling (TDCS). Their main LoRA comparisons use Curriculum, Random and Mix on Sudoku, iGSM and KodCode. They also examine harder-example adjustment and allocation weights. Their conclusion proposes broader optimization settings and scheduling methods. The questions below are **our extensions**, not findings or author promises. They do not expand the core without approval.

1. **Can a learned schedule be reused?** Compare online transfer-based sampling with reciprocal cross-seed replay of its exact depth tape, its own per-seed matched shuffle and a development-frozen clock. Use §3.3 pairing and §5.2 inference. Report both schedule divergence and accuracy per unit of compute. If replay transfers well, online measurement might be unnecessary in this regime. Test equivalence rather than inferring it from a null.
2. **When do readiness and transfer disagree?** At fixed checkpoints, use independent diagnostic examples to estimate `Re(i,j) = (g_i · g_j)/(g_i · g_i)` for target depth `i` and update depth `j` (their Eq. 6). Freeze parameter subset, averaging, replicate probe batches and a near-zero denominator rule on D. High probe accuracy at depth `k` need not imply that training on `k+1` preserves earlier skills. Compare predictions to observed held-out loss changes after matched short updates from identical checkpoints. Distinguish noisy first-order gradient alignment from actual AdamW updates.
3. **Does transfer predict delayed forgetting or just immediate progress?** Compare fixed versus transfer-weighted replay at equal total replay slots, holding unlock times fixed. Separately vary clustered versus spread review at matched per-depth counts and last exposure. Measure old-depth loss immediately and after a fixed shared interference stream. This connects curriculum timing to interleaving without changing the core gate.

Use diagnostic streams independent of E. Any probe of locked harder depths gives the controller additional information: budget and disclose it symmetrically, or keep it offline. A proxy that changes TDCS's update rule must be labeled as an adaptation, not a reproduction. Freeze one extension and its cost comparison before using fresh confirmation seeds.

## 7. Stages and acceptance criteria

**After approval only.** Use [ORCD planning guidance](compute_orcd.md). The earlier GPU-hour estimates did not price this design.

**Both pilots require [W&B tracking and recoverable checkpoints](compute_orcd.md#pilot-logging-and-checkpoints).** Keep one W&B run per schedule across restarts. Log aggregate development and gate metrics only; the sealed exam stays offline. Preserve the gate streak, next probe and per-level data cursors so resuming cannot repeat a look or alter advancement. Keep §5.3 snapshots for T1 and LoRA adapters plus the frozen base revision for iGSM. Verify a restart and an independent backup before clearing working files.

- **Phase 0:** validate generator, solver, disjointness, counters, deterministic same-seed replay, crossed donor tapes, gate stalls, token conservation and exact shuffles. Freeze model, tokenizer, optimizer, candidate budgets and selection rules. Benchmark complete arms including evaluation, checkpoint storage, restart and probe costs. Record actual parameters and hardware.
- **First T1 pilot: two training runs, then stop.** Use one shared development seed for `SHUF` and `GATE+R` on the proposed ~85M decoder. Verify actual size, peak memory, full-loop time and gate logs. Check §2's shuffle range, whether shuffle exceeds 20% accuracy on at least one depth ≥3, and whether gating reaches depth 3 (`τ = 0.80`). Report stalls and costs on D. A single seed cannot assess switch-time variation across learners. All subsequent stages require a separate decision.
- **Development:** qualify T1 on D, tune the three policies, plan variance and cost, then rehearse all ten arms on one additional donor pair. Budget `10 × 2m` confirmation runs separately from all development and optional work. Confirm checkpoint storage and offline scoring feasibility, including the diagnostic panels.
- **Before confirmation:** timestamp and hash the hypotheses, margins, analysis script, sample size, donor pairs, seed and split manifests, failure policy and enabled panels. A failed rehearsal requires documented repair and another independent check. No retrospective preregistration.
- **Confirmation:** archive schedules, raw decisions, per-depth tokens, model states, predictions, costs and scripted analyses. Retry only documented infrastructure failures from verified state or the identical seed. Preserve every attempt; no replacement of poorly performing learners. If a primary pair remains incomplete, report missingness and available estimates without a confirmatory claim. Release artifacts only after public-repo review.
- **Deferred for T1:** T2 addition to multi-operand addition, alternate sizes (20M/300M), pretrained chain models, tuning replay rates, transfer-aware policies and natural domains each require a separate decision and protocol. No extrapolation to human learning, general LM pretraining or larger models from T1 alone.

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
