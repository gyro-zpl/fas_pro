# Master's Thesis Oral Defense Script (Concise Spoken Version)

**Title:** *From Prompting to Structured Alignment: Individual, Population, and Temporal Boundaries of LLM Survey Simulation*  
**Candidate:** Chenyu Yuan (Computer Science, FST, University of Macau)  
**Supervisor:** Prof. Pengyang Wang  
**Target Duration:** ~10–12 minutes (~1,150 spoken words at a calm 95–110 wpm; ~1 minute per slide)

> **Speaking Tips:** Short sentences, clear pauses (`[PAUSE]`), and one core message per slide. Bold words mark what to emphasize when pointing at the slide.

---

## Slide 1 — Title & Motivation (~1.0 min | ~100 words)

Good morning, Chair and committee members. Thank you for being here.

I am Chenyu Yuan, supervised by Professor Pengyang Wang. My thesis is: **"From Prompting to Structured Alignment: Individual, Population, and Temporal Boundaries of LLM Survey Simulation."**

Traditional social surveys are slow and expensive, so researchers have proposed using Large Language Models as *"virtual respondents."* Most studies ask whether an LLM looks plausible on average.

We take a different approach—a **boundary study** built around three questions:
1. **How much** does fine-tuning buy over prompting?
2. **Where** does that gain sit, and **why**?
3. **What does it not buy**, at the population level and across time?

`[PAUSE]`

---

## Slide 2 — Background & Research Gap (~0.8 min | ~85 words)

In **2023–2024**, early work used zero-shot prompting to simulate survey responses, while critics warned about distorted variance and regression bias.

In **2025–2026**, the field split into two fronts. Fine-tuning papers like *SubPOP* and *DSA* cut aggregate distribution gaps. Meanwhile, empirical audits—including *PNAS 2025* and late-2026 studies—showed that LLMs still trail classical regressions and collapse individual diversity.

What was missing is a **unified benchmark** testing an aligned LLM across **individual**, **population**, and **temporal** levels against strong non-LLM baselines on identical inputs.

---

## Slide 3 — Two Pipelines: PAS & FAS (~1.1 min | ~115 words)

*[Point to Figure 1]*

We built two pipelines on flagship U.S. surveys.

On the **left** is **PAS**—individual-level simulation on the **ANES** election survey (2016–2024). Given a voter profile and a candidate, the model predicts a **0-to-100 feeling thermometer score**. We LoRA fine-tune compact 8B models and compare them against the base LLM and **HistGB**, a strong gradient-boosting baseline.

On the **right** is **FAS**—population-level simulation on the **GSS** policy survey (2004–2022, targeting **2024**). We extrapolate historical trends with Iterative Proportional Fitting to build a statistical teacher distribution, **$Q^{\ast}$**, fine-tune an 8B Llama-family model on it, and compare the LLM directly against **sampling from $Q^{\ast}$ without any LLM**.

`[PAUSE]`

---

## Slide 4 — Data Cleaning & Evaluation Protocols (~1.0 min | ~105 words)

First, we audited the raw ANES corpus and fixed three major defects.

Starting from **132,948 raw rows**, we removed **23,060** social-group rows mixed into the candidate column, **3,588** invalid scores, and **8,141** duplicates caused by trailing periods in candidate names—leaving **98,159 clean rows**.

We separate two protocols:
- **Protocol R** holds out **20% of respondent numbers within each wave** by hash, giving **2,726 in-distribution rows** in 2016–2019 across three seeds.
- **Protocol T** trains on **2016–2020**, validates on **2022**, and tests on **2024**.

Crucially, I say *"held-out respondent numbers,"* not *"new people,"* because ANES files lack a cross-wave person ID.

---

## Slide 5 — RQ1: How Much Does Fine-Tuning Buy? (~1.1 min | ~115 words)

*[Point to Table 3.1 & Table 3.2]*

Here is **RQ1**: how much does LoRA fine-tuning buy?

Look at the ladder on 2016–2019:
- Predicting the mean gives **32.65 MAE**.
- **Prompting alone**—base Qwen3-8B—reaches **24.15 MAE**.
- **LoRA fine-tuning** (updating just 0.27% of weights) drops MAE to **21.35**, with **0.666** correlation and **0.525** choice accuracy.
- **HistGB** reaches **20.63 MAE** and **0.702** correlation.

So fine-tuning closes **79.5% of the MAE gap** from base LLM to HistGB—replicated by a second checkpoint, DeepSeek-R1-Distill, at **21.37**.

**However**, it never closes the last **20.5%**. Worse, compared with HistGB, the LLM loses on **RMSE (31.42 vs. 25.92)**, **tie-aware choice (0.481 vs. 0.550)**, and has **8 times worse calibration (ECE 0.138 vs. 0.017)**.

`[PAUSE]`

---

## Slide 6 — RQ2: Where the Gain Sits (12/12 U-Shape) (~0.9 min | ~95 words)

*[Point to Figure 3.1]*

Why does a model close on MAE blow up on RMSE and calibration?

When we split each year into **true-score quartiles**, a striking U-shape appears. In **every year**, the fine-tuned LLM **beats HistGB at the tails** (Q1 and Q4) and **loses badly in the middle** (Q2 and Q3).

This crossing holds in **all 12 out of 12 cells** ($p = 0.0003$), with a **+16.02 MAE** middle-minus-tail gap ($p < 0.0001$). Their error–extremity correlations have **opposite signs** ($-0.184$ vs. $+0.232$). And DeepSeek-R1-Distill repeats the exact same **12/12** pattern.

---

## Slide 7 — Mechanism: Tri-Modal Collapse (~1.0 min | ~105 words)

*[Point to Figure 3.2 & Table 3.4]*

The prediction histogram explains **why**.

While HistGB predicts smoothly across 0 to 100, **99.5% of fine-tuned Qwen3-8B outputs collapse into just three narrow bands**: **0–9**, **exact 50**, and **90–100**. Less than **0.5%** fall in between. DeepSeek shows the exact same collapse (**96.9%**).

Next-token cross-entropy turns continuous 0–100 regression into a **three-class classifier: cold, neutral, or warm**.

That explains everything: on polarized tails it wins—in fact, **Donald Trump** is the **only** top-10 candidate where Qwen3-8B beats HistGB (**$-2.68$ MAE**). On moderate voters, however, it inflates RMSE, hurts calibration, and creates heavy rating ties.

`[PAUSE]`

---

## Slide 8 — RQ3a: Population Level — Prior Beats LLM (~1.1 min | ~115 words)

*[Point to Table 3.5 & Figure 3.3]*

Now **RQ3**, Part 1: what does fine-tuning **not** buy at the population level?

On 2024 GSS policy triples—**EDC** and **EHC**—fine-tuning works well relative to the base Llama-3 8B model: **SFT-v3** cuts marginal and joint JS divergence by **93% and 82% on EDC**, and **76% and 64% on EHC**. Ablations show **SFT**, not RAG or quota annealing, drives this gain.

**Yet direct sampling from our statistical prior $Q^{\ast}$—with no LLM—beats every LLM condition** across all 10 seeds (EDC **0.0004 / 0.0076** vs. **0.0040 / 0.0215**).

Our error decomposition proves why: **LLM generation error relative to $Q^{\ast}$ dominates $Q^{\ast}$'s own reconstruction error**. For unconditional distribution matching, a classical prior wins.

`[PAUSE]`

---

## Slide 9 — RQ3b: Temporal Split & Validity Audits (~1.2 min | ~125 words)

*[Point to Figure 4.1 & Table 4.1]*

Finally, **RQ3**, Part 2: temporal transfer from 2016–2020 to 2024.

At first glance, correlation collapses to **$-0.029$ in 2024**, and adding 2022 to training does not help. Crucially, **HistGB also collapses to $-0.030$**.

Two forensic audits explain why this is **not** a clean temporal test:
1. **Person-linkage audit:** Released ANES `caseid`s reset every wave (birth-year match is only **1.2%–2.6%**), so cross-wave person isolation is unverifiable.
2. **Covariate audit:** 2020 has reversed party coding (50% of `train_r`), and **2024 lost its text-coded political items**, collapsing all 3,421 test rows to **one identical profile**.

A dropout probe on clean 2019 data drops correlation from **0.714 to 0.166**, proving missing inputs drive most of the collapse. Our separate `v4_covariates` repair restores **575 profiles** as a validity check. Thus, temporal generalization remains unproven.

---

## Slide 10 — Pretraining Cutoffs & Ethics (~0.8 min | ~85 words)

Two brief checks on validity and ethics.

First, **pretraining cutoffs**: our models span March 2023 (Llama-3), December 2023 (DeepSeek/Llama-3.1), and April 2025 (Qwen3-8B). Post-2023 pretraining gives **no memorization edge**—Qwen3 and DeepSeek score identically (21.35 vs. 21.37), and both lose to HistGB—though semantic look-ahead cannot be ruled out.

Second, **ethics**: synthetic respondents cannot replace real humans. As *PNAS 2025* warned, LLM bots already pass 99.8% of online attention checks. Synthetic simulation must stay strictly audited, labelled, and paired with non-LLM baselines.

---

## Slide 11 — Summary & Closing (~0.8 min | ~85 words)

To wrap up, this thesis maps three clear boundaries for LLM survey simulation:

1. **How much?** LoRA fine-tuning closes **79.5%** of the gap to HistGB, but leaves **20.5%** unclosed and degrades RMSE and ECE.
2. **Where and why?** A **12/12 U-shaped crossing** driven by **99.5% tri-modal collapse**—strong on polarized tails like Trump, weak on moderates.
3. **What was not bought?** A classical prior $Q^{\ast}$ beats the fine-tuned LLM on unconditional population matching, and temporal generalization requires covariate and linkage audits before interpretation.

Thank you very much. I welcome your questions.

---

# Quick Q&A Cheat Sheet (30-Second Spoken Answers)

### Q1. The LLM loses to HistGB and $Q^{\ast}$—is this just a negative result?
> No, it is a **mechanistic boundary result**. Fine-tuning genuinely works—closing **79.5%** of the PAS gap and cutting FAS divergence by **93%/82%**. Our key contribution is diagnosing *why* the remaining gap persists—**99.5% tri-modal collapse** in PAS and **generation error > reconstruction error** in FAS—so practitioners know exactly when an LLM helps and when classical models win.

### Q2. Why 8B open-weight models instead of GPT-4o or 70B models?
> Three reasons: (1) we need parameter-level **LoRA fine-tuning** across controlled seeds and exact log-probability readouts; (2) recent 2025 work (*SocSci210*) shows fine-tuned 7B–8B models match or beat prompted frontier models on survey tasks; and (3) comparing an 8B model against CPU-trained HistGB and IPF tests practical cost-effectiveness.

### Q3. Why didn't you retrain everything on the repaired `v4_covariates` table?
> For **benchmark auditability**. The legacy feature script could not identically regenerate every derived feature in frozen `v3`. Rather than silently mixing incompatible tables, we kept `v3` frozen, built `v4_covariates` directly from raw CSVs as a validity proof (restoring 1 → 575 profiles in 2024), and quantified the missing-input impact via our 2019 dropout probe. Full retraining is our top next step.

### Q4. Can you fix the tri-modal collapse?
> Yes—our mechanism predicts a direct fix. Cross-entropy treats `"49"`, `"50"`, and `"51"` as unrelated classes. Switching to an **ordinal/MSE loss**, a **regression head**, or **Semantic Similarity Rating (SSR)** (Maier et al., 2025; Heath & Alexander, 2026) should restore interior resolution, improve RMSE and ECE, and reduce ties.

### Q5. Could Qwen3-8B (2025) have memorized ANES 2016–2024?
> Direct row memorization cannot explain our results: Qwen3-8B (2025) and DeepSeek-R1-Distill (Dec 2023 base cutoff) get nearly identical MAE (**21.35 vs. 21.37**), both lose to untrained HistGB, and both collapse on covariate-depleted 2024. Still, we explicitly note that **semantic look-ahead** about named politicians cannot be ruled out.

### Q6. Why say "held-out respondent numbers" instead of "unseen respondents"?
> Because our **person-linkage audit** proved released ANES `caseid`s reset inside each wave (birth-year match is only 1.2%–2.6%) and 2020 uses a random `ResponseId`. Within a wave there is zero overlap, but cross-wave person identity is not guaranteed—so we use exact, honest terminology.

### Q7. If $Q^{\ast}$ beats the LLM in FAS, why train an LLM on GSS at all?
> That is the exact boundary we wanted to establish. For **unconditional tabular generation** over fixed variables, sample directly from $Q^{\ast}$—it is faster and more accurate. An LLM only earns its place in **conditional or open-ended tasks** (like novel vignettes or free-text rationales) where a fixed contingency table cannot operate.

### Q8. How does this compare to 2025–2026 papers like SubPOP (ACL 2025) or DSA (Findings of ACL 2026)?
> They are complementary. *SubPOP* and *DSA* focus on optimizing **aggregate distribution fit**. We examine the **individual-versus-population trade-off** on identical inputs—uncovering tri-modal collapse under token cross-entropy, benchmarking against HistGB and $Q^{\ast}$, and auditing raw survey pipeline defects that can masquerade as temporal decay.
