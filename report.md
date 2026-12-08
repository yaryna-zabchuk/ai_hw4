---
title: Ukrainian School Math with Small LLMs
author: Yaryna Zabchuk
course: Artificial Intelligence · UCU
date: 2026-12-08
---

## Introduction

We make Gemma-3-4B-it and MamayLM-Gemma-3-4B-IT-v1.0 solve grade-5 math problems in Ukrainian and compare prompting, tool use, voting and LoRA fine-tuning on one validation split. The final system is a vote of four runs in which the model writes Python and we only execute it. It reaches **1.000** on validation and **0.99531** on the public leaderboard. For comparison, the organisers' CoT baseline is 81–84% and Qwen3-4B reaches 97.5%.

**Links.** Code: [`UCU_AI_hw4_Zabchuk.ipynb`](UCU_AI_hw4_Zabchuk.ipynb). LoRA adapter: [huggingface.co/yaryna-zabchuk/MamayLM-4B-uk-school-math-lora](https://huggingface.co/yaryna-zabchuk/MamayLM-4B-uk-school-math-lora). Final Kaggle submissions: `submission_vote4_ft_sc.csv` (0.99531) and `submission_vote3_sc_tiebreak.csv` (0.99344).

## Validation Setup

We held out 20% of `train.csv` (306 of 1,526 problems, stratified by 29 skills, seed 42). Every experiment uses these 306 problems. The other 1,220 were used only for fine-tuning data. With 6–12 problems per skill, per-skill scores show *where* a method fails, and only overall accuracy is used to choose methods.

The answer is the first number after the last `Відповідь:`, normalised to the canonical form. In `D-MUL10` the form depends on the input: `926 : 1000` must become `463/500`, but `4,56 · 100` stays a decimal. Models ran in Unsloth with 16-bit weights and greedy decoding. vLLM did not start with Gemma-3 on the T4, so we dropped it.

## Prompting Baselines

**Protocol.** Zero-shot (answer line only) and CoT (step by step in Ukrainian), both models, same split.

| Model | Zero-shot | CoT |
|---|---:|---:|
| Gemma-3-4B | 0.631 | 0.781 |
| MamayLM-4B | 0.686 | 0.797 |

CoT fixed multi-step problems (`WORD-2`, `AVG`, `N-ORDER` reached 1.0) but **broke multi-digit arithmetic**: `D-ADD` (MamayLM) fell from 1.0 to 0.27 and `N-ADD-MULTI` (Gemma) to 0.25. The model copies the column method and loses carries (`2,8 + 9,5` becomes `11 + 1,3 = 11,3`). The models know *what* to compute but not how to compute it, which led us to tool use.

## Tool Use: Prompts v1–v5

**Protocol.** The model writes a one-sentence plan, one Python block ending with `print(answer)`, and `Відповідь:`. We run the code in a separate process (10 s timeout, `Fraction`, `Decimal` and `math` imported). The printed value is the answer, and the text answer is used only if the code fails. When they disagreed, the code was right about 9 times more often. Each prompt version was written from the errors of the previous one.

| Prompt | Change | Gemma | MamayLM |
|---|---|---:|---:|
| v1 | plain instruction | 0.827 | 0.771 |
| v2 | `Decimal` for decimals, "answer exactly what is asked", 4 examples | 0.908 | 0.931 |
| v3 | `Fraction(a, b)` for integer division, mixed numbers, rounding example | **0.961** | 0.954 |
| v4 | reference block: units, quotient/remainder, volume | 0.958 | 0.971 |
| v5 | 5 rules from v4 error analysis + 1 example | 0.958 | **0.987** |

v1 fixed integer arithmetic, but floats made answers like `5578834038405201/562949953421312` (`D-SUB` 0.0), and the model often answered a different question (the whole fraction instead of the numerator). v2 fixed decimals and v3 fixed mixed numbers (`F-MIXED` 0.57 → 1.0). The remaining errors were **domain knowledge** (`дм` read as inches, "1 т = 100 ц", "неповна частка" computed with `%`) and literal copying of examples (`+50 … // 100` used for thousands).

**Failed attempts.** v4 improved MamayLM (`N-ROUND` 0.67 → 1.0) but hurt Gemma (`F-MIXED` 1.0 → 0.71), and v5 broke Gemma's rounding. So each model kept its own best prompt: v3 for Gemma, v5 for MamayLM. The v5 rules use different numbers from the validation problems, but they were written from validation errors, so later validation scores are optimistic. We stopped changing prompts here.

## Voting and Self-Consistency

Every validation problem is solved by at least one tool-use run, so the models make *different* mistakes. A majority vote of MamayLM v5, Gemma v5 and Gemma v3 reaches **0.997**. On test the three runs agree on 92% of problems, and the public score rose from 0.98689 (MamayLM v5) to 0.99063.

Where the runs disagree (27 validation, 284 test problems), we sampled 5 more MamayLM solutions at temperature 0.7. **As 5 extra votes they made validation worse** (0.990): one model outvotes the others and the diversity is lost. As one vote it was also worse (0.993). **Only as a tie-breaker** when all three answers differ, it kept 0.997, changed 12 test answers and gave **0.99344**.

## Fine-Tuning: Self-Distilled LoRA

**Idea.** Move the long v5 prompt (7 examples, rules, reference block) into the weights, so the model works with a one-sentence prompt.

**Data.** MamayLM v5 solved the 1,220 training-part problems. We kept a solution only if its executed code gave the gold answer (rejection sampling): 1,203 solutions. The few-shot prompt was replaced by the short one. No validation, external data or other models were used.

**Training.** Unsloth + TRL `SFTTrainer`, QLoRA (4-bit base), LoRA r = 16, α = 16 on attention and MLP (0.69% of parameters), 2 epochs, batch 8, lr 2e-4, loss on answers only; 11 minutes on one T4.

| System | Prompt | Validation | Public LB | Val. generation time |
|---|---|---:|---:|---:|
| MamayLM base | v5, few-shot | 0.987 | 0.98689 | ~830 s |
| MamayLM + LoRA | short, no examples | 0.987 | **0.99157** | **331 s** |

The adapter matches the few-shot model on validation, beats it on the public leaderboard and is 2.5× faster. Its weakest skills (`P-PCT`, `U-MASS`) are those where the teacher had the fewest correct solutions. We did not test base MamayLM with the short prompt, so the gain from fine-tuning alone is not measured.

## Final System

A vote of four runs: LoRA MamayLM, MamayLM v5, Gemma v5 and Gemma v3. A 2:2 tie goes to the LoRA model, and if all four differ, the MamayLM samples decide. It reaches **1.000** on validation and **0.99531** on the public leaderboard. Since the late choices were made on validation, the leaderboard is the more honest estimate. It was used only to pick the two final submissions. The `hints` and `typical_errors` columns were not used and could serve for DPO in future work.

**Rules.** All answers come from Gemma-3-4B or MamayLM-4B (base or our LoRA). Python only runs code that the model wrote. We used no hand-written solver, proprietary LLMs or external data, and no tuning on test.

## How to Reproduce

1. Import `UCU_AI_hw4_Zabchuk.ipynb` to Kaggle: GPU T4, Internet on, Persistence *Files only*, competition data as input, secret `HF_TOKEN`.
2. Run sections in order. Every run is cached in `/kaggle/working/hw4/results/` and reloaded later.
3. Unsloth cannot load a second model in one kernel: when asked, restart, re-run sections 0–2 and continue.
4. Submissions are written to `/kaggle/working/hw4/`. A full test run takes 1–1.5 h on one T4.

## Appendix

**A. All experiments** (validation 306 problems; public LB = 30% of test).

| # | System | Validation | Public LB |
|---:|---|---:|---:|
| 1 | Zero-shot, Gemma / MamayLM | 0.631 / 0.686 | |
| 2 | CoT, Gemma / MamayLM | 0.781 / 0.797 | |
| 3 | Tool use v1, Gemma / MamayLM | 0.827 / 0.771 | |
| 4 | v2: `Decimal` + rules + 4 examples | 0.908 / 0.931 | |
| 5 | v3: `Fraction` for division, rounding, mixed numbers | 0.961 / 0.954 | |
| 6 | v4: + reference block | 0.958 / 0.971 | |
| 7 | v5: + 5 rules from error analysis | 0.958 / 0.987 | MamayLM 0.98689 |
| 8 | Vote: v5 MamayLM + v5 Gemma + v3 Gemma | 0.997 | 0.99063 |
| 9 | #8 + 5 self-consistency samples as votes | 0.990 | |
| 10 | #8 + samples as one vote | 0.993 | |
| 11 | #8 + samples only as tie-breaker | 0.997 | 0.99344 |
| 12 | LoRA MamayLM, short prompt | 0.987 | 0.99157 |
| 13 | Vote of 4: LoRA + #8, tie-breaker as in #11 | **1.000** | **0.99531** |

**B. Validation accuracy by prompting strategy.**

![Validation accuracy by prompt](images/val_by_prompt.png)

**C. Per-skill validation accuracy** (skills sorted from hardest to easiest).

![Per-skill accuracy](images/per_skill_heatmap.png)

**D. LoRA training loss.** The loss falls from 0.46 to 0.015. It is low because the targets are the model's own greedy outputs, so overfitting was checked on validation, not on train loss.

![LoRA train loss](images/ft_loss.png)
