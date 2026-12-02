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
- **Step 3 (Raw DLA, 25-country mean):**
  - **Late Attention dominates raw DLA at the final token:** `9_attn_out` (~+4.9), `10_attn_out` (~+4.55), `8_attn_out` (~+3.4), with smaller boosts from `5_attn`, `6_attn`, `7_attn` (~+0.9 to +1.05 each).
  - **Late MLPs contribute less than half as much directly:** `9_mlp_out` (~+2.2), `10_mlp_out` (~+1.95), `8_mlp_out` (~+1.25).
- **Step 3b (Full 12x13 Transformer DLA Heatmap, 25-country mean):**
  - Out of 144 heads, almost all are ~0 and a tiny handful of sparse heads dominate:
  - **Top positive heads:** `L9H8` (+3.96), `L10H0` (+3.74), `L8H11` (+2.24), `L8H6` (+1.02), `L10H3` (+0.98).
  - **Top negative heads (hidden by layer-level bar chart!):** `L10H7` (-1.67), `L8H10` (-0.97), `L11H10` (-0.60). *(Note: `L10H7` and `L11H10` are the famous copy-suppression / negative mover heads from GPT-2 literature, rediscovered here from scratch!)*
  - **MLPs:** `L9` (+2.07), `L10` (+1.81), `L8` (+1.18), `L11` (-0.55).
- **Step 3c (Averaged Attention Patterns from final `' is'`, 22 single-token countries):**
  The glowing heads split cleanly into **3 distinct functional families**:
  1. **Factual extractor heads (locked onto `18: <COUNTRY>`):** `L9H8` (**94%** on `<COUNTRY>`!), `L8H11` (**74%**), `L10H0` (**64%**), `L10H10` (20%, rest BOS). They ignore `Tokyo`/`Berlin` and pull the fact directly from the `<COUNTRY>` token.
  2. **Pure 2-shot induction/format head (`L8H6`, +1.02):** **71% on `13: Berlin`, 25% on `6: Tokyo`, ~1% on `<COUNTRY>`!** It never reads `<COUNTRY>`, so it can only boost generic "capital/city" tokens. (`L10H3` is a hybrid: 16% `Berlin`, 8% `Tokyo`, 14% `<COUNTRY>`.)
  3. **Negative/braking heads (`L10H7`, `L8H10`, `L11H10`):** Attend to `<COUNTRY>` (23% to 48%) plus `Berlin`/`Tokyo` and BOS while pushing the capital logit down.
  - **Testable prediction for Step 4:** Subtracting `mean(other capitals)` should make `L8H6` collapse to ~0, while `L9H8`, `L10H0`, and `L8H11` survive!

## 4. Step 4: Red-Teaming
- Compare **zero-shot vs. 2-shot** DLA (using `logit(correct) - mean(logit(other capitals))`) to separate pure factual recall from in-context formatting heads.
- Test prompt rephrasings and check specific-capital vs. generic-city boost.
