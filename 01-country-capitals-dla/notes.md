# Mini-Project 1: Where Does GPT-2 Small "Know" Country Capitals?

- **Date:** 2026-11-28
- **Model:** `gpt2` (GPT-2 Small, via TransformerLens 4.0 `TransformerBridge`)

## 1. Question
Where in GPT-2 Small does country-to-capital retrieval happen, and is it driven primarily by MLPs or attention heads?

## 2. Step 1: Dataset & Prompt Findings
- **Zero-shot failure:** `"The capital of {country} is"` got 0/29 at Top-1 and Top-5 (only 2/29 at Top-10) because base GPT-2 predicts sentence continuations (`" the"`, `" located"`, `" a"`).
- **1-shot vs. 2-shot:** Both hit **25/29 (86.2%)** strict Top-1 (`k=1`) on the 29 single-token capitals (out of 33 tested).
- **Notable failure pattern:** Almost every mistake was the country's largest / most famous non-capital city:
  - 2-shot mistakes: `China -> ' Shanghai'`, `Turkey -> ' Istanbul'`, `Canada -> ' Toronto'`, `Australia -> ' Sydney'`
  - 1-shot mistakes: `Austria -> ' Berlin'`, `Turkey -> ' Istanbul'`, `Canada -> ' Toronto'`, `Australia -> ' Sydney'` (`China` flipped right, showing borderline margin sensitivity to small prompt changes)

## 3. Step 2 & 3: Logit Lens & DLA
- **Step 2 (Logit Lens, 25-country mean):**
  - Flat near 0 from `0_pre` through `5_pre` (< 0.6 logit), tiny rise through `8_pre` (~3.0), then a sharp climb across **Layers 8, 9, and 10** (`3.0 -> 20.2` by `11_pre`), dipping slightly at `11_mlp` (`20.2 -> 19.6`).
  - Surprising visual clue: the steepest jumps are on `pre -> mid` steps (`8_pre->8_mid`, `9_pre->9_mid`, `10_pre->10_mid`), meaning **late Attention** writes more directly at the final token than late MLPs.
- **Step 2 Bonus (Failure Autopsy on the 4 mistakes):**
  - Both the true capital and wrong major city climb together from `0 -> ~20` (gap is only ~0.5 to 1.0 logits!), meaning most of the raw logit climb is "major city of country X", not just "capital".
  - **Australia (`Canberra` vs. `Sydney`) & Canada (`Ottawa` vs. `Toronto`) & Turkey (`Ankara` vs. `Istanbul`):** **Confirmed `model.b_U` hypothesis!** Unembedding bias `b_U` gave huge static head starts to the more frequent cities: `Sydney` (+0.886) vs `Canberra` (-0.138, **+1.024 gap**), `Toronto` (+1.318) vs `Ottawa` (+0.607, **+0.711 gap**), `Istanbul` (-0.048) vs `Ankara` (-0.346, **+0.298 gap**). For Australia, the 12 layers actually computed `Canberra`, and `b_U` overruled it at the very end!
  - **China (`Beijing` vs. `Shanghai`):** Opposite mechanism! `Beijing` actually had a *higher* `b_U` (+0.705 vs. +0.258), yet `11_mlp` pulled `Beijing` down harder than `Shanghai` at `11_mid -> final_post`, flipping the 2-shot prediction.
- **Step 3 (DLA):** *(pending)*

## 4. Step 4: Red-Teaming
- Compare **zero-shot vs. 2-shot** DLA (using `logit(correct) - mean(logit(other capitals))`) to separate pure factual recall from in-context formatting heads.
- Test prompt rephrasings and check specific-capital vs. generic-city boost.
