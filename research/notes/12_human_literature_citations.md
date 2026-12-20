# Human-literature citation rules for the spacing paper

## TL;DR
- Use these rules whenever paper text cites human spacing research, especially any expanding-vs-uniform text and the spacing-study write-up.
- **Expanding schedules have no reliable long-delay advantage over uniform ones in humans.** Never cite Landauer & Bjork (1978) or Cepeda et al. (2006) for "expanding greatly improves memory". Cite Latimier et al. (2021) and Kang et al. (2014) instead.
- **Our design (first and last review matched) corresponds to Karpicke & Roediger (2007) Exp. 3,** not their Exps. 1–2. Say "consistent with", never "reproduces".
- **Cepeda et al. (2006) is the citation for "deficient processing".** It rejects that account in humans mainly because it cannot produce the ridgeline (optimal gap growing with retention interval); details below.
- Carried over from the retired pilot-whitepaper checklist (2026-12-20). Full evidence and quotes: [01_citation_verification.md](01_citation_verification.md).

## Rules

| Source | Use it for | Do not use it for | Evidence |
|---|---|---|---|
| **Landauer & Bjork (1978)** | Origin of expanding schedules; a modest advantage (≈8–10 points) on a same-session test 30 min later | Any long-delay or "greatly improves memory" claim | Note 01 §7 |
| **Cepeda et al. (2006)**, *Psych. Bull.* 132(3), 354–380 | Spacing beats massing; expanding vs. fixed restudy is not reliably different (Table 8: 62.0% vs. 58.6%, t(42)=0.5, p=.61); candidate accounts | "Expanding greatly improves memory": it says the opposite and names Landauer & Bjork as a claim "with little apparent empirical backing". Also not for the phrase "one of the most robust results in cognitive psychology" (not its wording; usually traced to Dempster 1988) | Note 01 §1 |
| **Cepeda et al. (2006)**, theories section (≈pp. 368–370) | Candidate accounts: **study-phase retrieval, consolidation, encoding variability** ("survive"); **deficient processing** "does not readily survive" | Calling them established mechanisms; "retrieval difficulty" (that is Bjork / Karpicke & Roediger framing) | Note 01 §1(c) |
| **Karpicke & Roediger (2007)**, *JEP:LMC* 33(4), 704–719 | Exps. 1–2: equal beat expanding at 2 days, explained by delaying the first retrieval. **Exp. 3**: with the first retrieval matched, the schedule of later retrievals had no effect (Fs < 1) | "Reproduces" our result; retrieval practice ≠ restudy (our reviews are restudy); "long delay" there means 2 days | Note 01 §5 |
| **Latimier, Peyre & Ramus (2021)**, *Educ. Psychol. Rev.* 33, 959–987, https://doi.org/10.1007/s10648-020-09572-8 | Meta-analysis of expanding vs. uniform retrieval practice: g = 0.034, n.s.; not moderated by retention interval | Restudy claims without noting it covers retrieval practice | research.md §0 |
| **Kang, Lindsey, Mozer & Pashler (2014)**, *Psychon. Bull. Rev.* 21(6), 1544–1550, https://doi.org/10.3758/s13423-014-0636-z | Expanding higher *during* training (.49 vs. .41), equal at 8 weeks: the "during vs. after" dissociation | A general expanding advantage | research.md §0 |
| **Cepeda et al. (2008)** | Optimal gap grows with retention interval ("temporal ridgeline") | n/a | Psychol. Sci. 19(11), 1095–1102 |

**Suggested wording** (adapted from note 01 §7): "Expanding schedules were proposed by Landauer and Bjork (1978), who found a modest advantage on a same-session test, and underlie common flashcard schedulers. Later work shows no reliable long-term advantage over equal spacing (Cepeda et al., 2006; Karpicke & Roediger, 2007; Kang et al., 2014; Latimier et al., 2021)."

## What Cepeda et al. (2006) say about deficient processing (read from the full text, 2026-12-20)
Source: https://augmentingcognition.com/assets/Cepeda2006.pdf, section "Implications for Theories of Distributed Practice" (≈pp. 367–370).
- **Definition.** "Deficient processing theory is based on mechanisms that alter the amount of focus received by particular items." Example: inattention theory (Hintzman, 1974): at a short ISI "the learner pays less attention to something that is, by virtue of the short ISI, relatively more familiar."
- **Evidence for it:** massed study is worse even at very short retention intervals, and Hintzman, Block & Summers (1973) suggest the *second* presentation's trace is the weaker one.
- **Why it "does not readily survive":** the meta-analysis's main finding is that the optimal ISI grows with the retention interval. If a second study only changes a trace's strength and not its decay rate, one ISI would be best at every test delay, which contradicts that finding. Changing the decay rate does not rescue it, because manipulating the amount or depth of processing changes how much is learned but barely changes the forgetting rate, while ISI *does* change the forgetting rate ("longer ISIs produce more gradual forgetting curves"). They add that rewards for remembering do not reduce spacing effects (Hintzman et al., 1975). Verdict: "the challenges appear substantial", though "premature to say that all versions … are falsified."
- **Bottom line of the paper (abstract):** 839 assessments in 317 experiments; "ISI and retention interval operate jointly to affect final-test retention; specifically, the ISI producing maximal retention increased as retention interval increased." Expanding vs. fixed ISIs: no reliable difference (Table 8, all intervals: 62.0% vs. 58.6%, t(42) = 0.5, p = .61).

**Relevance to our results:** kept in the local, unpublished project notes until the spacing results are public.

## Still to verify
- Dempster (1988) exact wording, if the "most robust" phrase is used (UNVERIFIED in note 01).
- Landauer & Bjork (1978) is a book chapter. Its details come from secondary sources; the book itself is UNVERIFIED.
- FOREVER (arXiv 2601.03938) reports gains from increasing intervals. Address it directly in related work, with its different clock (update magnitude) and its replay regularization.
