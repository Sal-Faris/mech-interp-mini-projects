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

## 4. Step 4: Red-Teaming & Vocab / Neuron Checks
- **Lie #1 (City-Baseline Subtraction: `cap_dir - mean_cap_dir`, 25 countries):**
  - **All 4 Family 1 `<COUNTRY>` heads survived at ~88% to 92% specific:** `L9H8` (`+3.96 -> +3.49`), `L10H0` (`+3.74 -> +3.35`), `L8H11` (`+2.24 -> +1.99`), `L10H10` (`+0.54 -> +0.49`).
  - **Family 2 induction heads collapsed as predicted:** `L8H6` (`+1.02 -> +0.00`, 0% specific!), `L10H3` (`+0.98 -> +0.12`, 12%). `L8H10` (`-0.97 -> -0.09`, 9%) and `L8 MLP` (`+1.18 -> -0.14`, -12%) also collapsed.
  - **Mixed & specific braking:** `L9 MLP` (`+2.07 -> +0.50`, 24%) and `L10 MLP` (`+1.81 -> +0.75`, 42%) retained modest specific signal; `L10H7` (`-1.67 -> -1.04`, 62%) and `L11 MLP` (`-0.55 -> -0.53`, 97%) stayed strongly negative.
- **Full-Vocabulary Projection (`vec @ W_U`, France 2-shot prompt) -> The Venn-Diagram Circuit:**
  - Overturned our naive "capital-extractor" label: `L9H8`, `L10H0`, and `L8H11` actually dump **everything France-related** (`Hollande`, `France`, `French`, `Macron`, `Lyon`, `Paris`) into the residual stream!
  - `L8H6` boosts **major world cities/capitals** (`Seoul`, `Vienna`, `Helsinki`, `Istanbul`), `L8 MLP` boosts **broad world cities** (`Amsterdam`, `Baltimore`, `Toronto`, `Chicago`), and `L8H10` suppresses **countries/regions** (`France`, `Germany`, `Europe`) so the model doesn't repeat `France`. `L10H7` is classic copy-suppression (`France`, `Paris`, `Tokyo`, `Hollande`).
  - **`L8 -> L9 -> L10` MLPs form a coarse-to-fine funnel:** world cities (`L8`) -> European/Francophone capitals (`L9`: `Luxembourg`, `Brussels`, `Monaco`, `Tunis`) -> French cities (`L10`: `Nice`, `Tours`, `Lyon`, `Cannes`, `Marseille`).
  - **Unified mechanism (soft Venn-diagram / additive log-odds intersection):** Directly explains all 4 Step 1 mistakes (`Istanbul`, `Toronto`, `Sydney`, `Shanghai`, with `Istanbul` in `L8H6`'s top 12 and `Toronto` in `L8 MLP`'s top 12!):

$$\text{logit}(w) \approx \underbrace{\log P(w \mid \text{France})}_{L_9H_8 + L_{10}H_0 + L_8H_{11}} + \underbrace{\log P(w \mid \text{City})}_{L_8H_6 + L_8/L_9/L_{10}\text{ MLPs}} - \underbrace{\log P(w \mid \text{Country})}_{L_8H_{10}}$$
- **Lie #2 (Prompt Invariance: Zero-Shot & Colon List `"Japan: Tokyo\nGermany: Berlin\n{country}:"`):**
  - **Colon List matched 2-Shot almost identically:** exact same core heads (`L9H8 +2.62`, `L10H0 +1.36`, `L8H11 +0.98`, `L10H7 -0.35`) and late MLPs (`L9 +0.44`, `L10 +0.60`, `L11 -0.35`) fired even with `"capital"` and `"is"` removed.
  - **Zero-Shot:** Even though Zero-Shot got 0/29 Top-1, `L9H8` (`+2.08`), `L10H0` (`+1.02`), `L8H11` (`+0.30`), and `L10H7` (`-0.33`) still fired underneath `" the"`. Late MLPs stayed quiet because GPT-2 expects prose next instead of a city.
  - **`L11H2` (`+0.75` ONLY in Zero-Shot):** A "first-topic-in-prompt" head (attends to `France` in Zero-Shot, but gets pulled onto `Japan`/`Tokyo` at the start of 2-Shot and Colon List).
- **MLP Neuron Peek (`L8`, `L10`, `L11` MLPs on France):**
  - Found crisp individual neurons: `L8 N430` (`+0.61`, French/France), `L8 N1028` (`+0.45`, towns/geography), `L10 N133` (`+0.35`, cities), `L11 N1418` (`-0.95`, suppresses European nationalities/countries), `L11 N1113` (`-0.70`, brakes city tokens). Unlike sparse heads, MLP contributions are spread across many neurons (some messy/polysemantic).
