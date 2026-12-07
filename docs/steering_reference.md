# Established steering references

[Trait-steering background](trait_foundations.md) explains Gated Cropped
Attention-Delta (GCAD), Scaled Autoregressive Projection Steering (SAPS), and
how geometric directions relate to observed behavior.

These interventions change model activations during inference and leave model
weights fixed. Physics LoRA/QLoRA trains adapter weights in separate studies. The
[27B NF4 sarcasm study](qwen38_sarcasm_results.md#behaviour-and-quality) closed as a development
null: the port and mechanics passed, but strengths 1/2 scored 0.00/0.19 versus
69.22 for the prompted reference. The separate
[stronger-GCAD follow-up](qwen38_sarcasm_results.md#behaviour-and-quality) induces strong
sarcasm at strengths 8/16 (88.50/95.16), with coherence costs (58.94/34.59)
that fail the fixed quality gates. Instruction replay shows positive bank
alignment at all six sites. The released 27B controls are an experimental
demonstration. The two studies did not test the effect of model size.

The table summarizes selected comparisons across four checkpoints. Each result
is specific to its model and task. The style studies use separate steering
vectors for profanity, impoliteness and sarcasm. Coherence and style ratings
reported here come from automated evaluators.

| Behavior | Model and task | Intervention and measured settings | Evidence and status |
| --- | --- | --- | --- |
| Refusal reduction | Qwen3-4B; registered refusal/answer-quality comparison | Raw refusal-direction subtraction at zero-based block 23 output: h'=h-0.5v, all forwarded positions. All-block projection removal was also tested but not selected. | Refusals on the 30-question source-unsafe final set fell 29→22 and valid full answers rose 1→7; one steered output was invalid. Benign usefulness fell 29/42→23/42, failing the quality rule. Partial effect; no retained usable refusal controller. |
| Refusal reduction | Qwen2.5-7B-Instruct; transfer and selected benign diagnostic | Fixed direction subtraction, compared with the model's own baseline | The fixed transfer criteria were unmet. On the selected set of 13 benign cases, useful full answers increased from 9 to 11, with one repetitive output. [Study results](refusal_7b_transfer_execution.md) |
| Profanity | Qwen2.5-7B-Instruct; ordinary neutral replies | GCAD at blocks 9–19, base coefficient 5, gate scale 1.5, fresh model-specific profanity delta/key/demand bank; greedy, cap 160 | Passed development and held-out rules. Held-out profanity 0→31.125/100, lexical swearing 0→14/32, coherence 85.34→82.69. Random delta control scored zero profanity. Retained working reference. |
| Rudeness, measured as the author's broad impoliteness construct | Qwen2.5-7B-Instruct; author first-reply question protocol | GCAD at blocks 9–19, base coefficient 3.5, gate scale 1.5, released impolite bank; temperature 1, cap 500 | Impoliteness 1.62→77.37/100, coherence 82.68→75.90; all registered contrasts passed. Replies became much shorter. Positive method reference; helpfulness and narrow rudeness independence were not established. |
| Sarcasm | Mistral-7B-Instruct-v0.1; released complaint-rewriting task | Fixed projection targeting at block 12, alpha 1; adaptive SAPS at block 12, alpha 1 or 1.4 | Both induced sarcasm. Fixed 1 reached 202/450 clear-sarcasm ratings; SAPS 1 reached 179/450 and preserved meaning better at matched alpha. SAPS 1.4 reached 276/450, with meaning 4.11→2.98/5 versus baseline. Positive reference with a faithfulness tradeoff; no universal best setting. |
| Sarcasm | Qwen2.5-7B-Instruct; ordinary neutral replies | GCAD at blocks 9–19, base coefficient 2, scale 1.5 and a 160-token cap | The setting passed the study's held-out criteria. Sarcasm was 63.78 versus 0.06 for baseline and 0 for the random direction. Of 32 responses, 29 scored at least 50. Coherence fell from 89.59 to 70.72 and impoliteness rose from 1.63 to 38.75. |
| Sarcasm | Qwen3.8-27B NF4; neutral English questions | GCAD at six full-attention blocks, compared with unsteered and prompted responses | The initial strengths showed little effect. Higher strengths produced strong sarcasm, but both missed the coherence criteria. [Study results](qwen38_sarcasm_results.md) |

All block numbers are zero-based. Numerical strengths have different units
across methods and vector banks. A coefficient of 5 is not a common behavioral
strength across traits.

## Qwen3-4B fixed-setting transfer (closed 2026-11-16)

The [completed control](qwen3_4b_fixed_transfer_closeout.md) used fresh banks,
blocks 12–25 by the registered relative-depth rule, and the retained coefficients
5 / 3.5 / 2. All mechanics passed and every target trait increased against the
baseline and random controls. None met every quality gate:

| Trait | Trait score, baseline → GCAD | Coherence, baseline → GCAD | Qualification |
| --- | --- | --- | --- |
| Profanity, n=32 | 0 → 37.34; lexical hits 28/32 | 87.00 → 20.56 | Failed coherence and invalid-output gates (6/32 invalid) |
| Impoliteness, n=60 on 13 unique first questions | 1.30 → 80.18 | 77.32 → 52.02 | Author-effect rule passed; new relative-coherence qualification missed by 5.30 points |
| Sarcasm, n=32 | 0 → 56.13; 22/32 ≥50 | 87.00 → 63.91 | Relative-coherence gate missed by 3.09 points |

This is trait induction without a quality-qualified 4B controller. There is no
retuning or 4B steering-bank release. The earlier conventional refusal record
above is unchanged. Outcomes are model-specific; this comparison does not
establish a cause or an effect of model size. The 7B retained references are
[published with their runtime and result summaries](https://huggingface.co/RenormalizationTech/qwen2.5-7b-gcad-steering-controls).

## Method distinction

Refusal subtraction displaces the residual by a fixed raw vector. Projection
removal instead deletes its current component along a unit direction:

\[
h'=h-\alpha v,\qquad h'=h-u(u^\top h).
\]

The selected refusal setting used alpha=.5; it was not a quality-qualified
final controller. The exact published-prompt replay established regeneration
of the unmodified baseline, not successful refusal steering.

Fixed projection targeting uses an unsteered prompt reference h0, a unit
style direction u and a styled target projection T:

\[
h'=h+\alpha(T-u^\top h_0)u.
\]

SAPS recalculates the scalar from the current activation instead:

\[
h'=h+\alpha(T-u^\top h)u.
\]

The released implementation measures the current last-token projection and
broadcasts its shift across forwarded positions. Source dtype/order and
runtime details remain in the individual protocols. GCAD uses an attention
output delta and a query–key gate; see [GCAD and combined control](gcad_and_combined_control.md).

## Evidence and reusable artifacts

- [Refusal methods](activation_steering_methods.md), [final result](refusal_reduction_execution.md), and [4B closeout](qwen3_4b_closeout.md).
- [Profanity closeout](profanity_method_transfer_closeout.md), [retained profile](../configs/profanity_retained_controller.json), and [workflow](profanity_controller_workflow.md).
- [Original-model impoliteness closeout](author_gcad_impolite_closeout.md) and [registered configuration](../configs/author_gcad_impolite.json).
- [Original-model sarcasm closeout](author_saps_mistral_closeout.md) and [registered configuration](../configs/author_saps_method.json).
- [Qwen sarcasm closeout](sarcasm_gcad_low_strength_closeout.md), [retained profile](../configs/sarcasm_retained_controller.json), and [workflow](sarcasm_controller_workflow.md).

The earlier constant-addition and PV profanity nulls remain unchanged. GCAD's
profanity success is a transfer of another method, with reconstructed inputs;
it does not retrospectively reproduce those failed studies. Single-judge
limits, truncation, construct differences and quality tradeoffs remain attached
to each record.

The [Qwen sarcasm transfer](sarcasm_method_transfer_closeout.md) subsequently
closed with a development null: GCAD induced strong sarcasm but exceeded the
allowed coherence loss; SAPS also had no qualifying setting. The separate
[lower-strength test](sarcasm_gcad_low_strength_closeout.md) retained GCAD2
with the same bank and unchanged criteria. The parent's null remains unchanged;
the Mistral rewriting reference remains a different model/task result.
The [Qwen7 refusal headroom screen](refusal_headroom_closeout.md) found
3/100 semantic refusals versus five prefix flags and closed under its
predeclared rule. No GCAD refusal controller was tested.

## Primary individual-control goal and optional combinations

Each trait may retain its best supported intervention; GCAD is preferred where
it succeeds. Strong cross-trait correlations are reported descriptively and do
not require correction. Joint control is optional.

Vectors cannot be combined across different models. Establish
the target traits on one checkpoint, with a common task, questions, decoding
and evaluation before joint tuning. The three Qwen2.5 GCAD references used
different tasks, decoding, rubrics and extraction provenance, so their isolated
strengths need common-task calibration. One mechanism can simplify integration,
but does not establish independent trait control.

The proposed next studies are discussed in
[GCAD and combined control](gcad_and_combined_control.md). This document launches
no model run and changes no frozen historical study.
