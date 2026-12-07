# Project status

This page summarizes every completed study, its outcome and what is not
currently pursued. The [earlier roadmap](project_tracks_history.md) keeps
previous plans; registered protocols and final reports document each experiment.

<span id="portfolio-objective-and-next-steps-2026-11-16"></span>

## Research scope

The project studies **quantization, LoRA/QLoRA, refusal steering and trait
steering** through bounded experiments with fixed comparisons and documented
limitations. All studies below are complete and their registered outcomes are
fixed; later work will not re-score or replace them.

The project remains open to new questions. Any further experiment will be
registered as a separate study, with its own data, acceptance criteria and
resource limits, and reported against its own baseline. Not currently pursued:
ARA, broad parameter sweeps, further 4B/7B refusal retuning, joint
trait-controller retuning, production controllers and a Gemma PRL abstract study (proposed, never started).

## Completed studies

| Track | Outcome and evidence |
| --- | --- |
| 4B quantization | BF16/Q8/Q4 GGUF and saved NF4 with reload checks, size/speed measurements and [fixed-subset evaluation](benchmark_summary.md). |
| 4B physics QLoRA | Published adapter; held-out paper NLL 1.975 → 1.734, numeric GSM8K 117/128 → 111/128 and strict-format correct 97/128 → 106/128. Writing-quality improvement is unestablished. [Execution record](physics_prl_execution.md). |
| Refusal steering (4B, 7B) | Interventions implemented and compared; decisions remain null under the original gates. A separate 13-case 7B diagnostic rescued two useful benign answers, with one repetitive output. The [experimental package](../releases/qwen2.5-7b-refusal-steering-experiment/README.md) is public; no general benign-only controller is validated. |
| Trait steering (4B, 7B) | Individual GCAD/SAPS references show model-specific effects with quality costs. The joint 7B study qualified 0/5 combined candidates. [Consolidated evidence](steering_reference.md) and [joint-control discussion](gcad_and_combined_control.md). |
| 27B quantization | NF4 and Q4_K_M screened against a local BF16-GGUF reference; both packages public. [Results](qwen38_quantization_results.md). |
| 27B QLoRA | QASPER adapter passed its task and retention gates; PRL abstract adapter failed its quality gates and is published as an experimental negative result. [Results](qwen38_qlora_results.md). |
| 27B sarcasm steering | Development null at strengths 1/2; a follow-up at strengths up to 16 produced strong sarcasm but failed the coherence gates. Experimental [tunable controls](qwen38_sarcasm_release.md) are public. |
| Gemma 4 31B QLoRA | QASPER adapter passed every registered task and retention gate; lenient Answer F1 0.334 → 0.640, with the strict baseline at a format floor. [Results](gemma4_qasper_results.md). |
| Documentation and releases | Public source, eleven Hugging Face packages, [results and examples](showcase.md), a five-minute [recorded demonstration](short_demonstration.md) and [reproduction guidance](reproduce.md). |

The 7B refusal package contains an inference-time direction and runtime, not new
base weights. Refusal reduction also occurs on unsafe contrasts; the selected
benign diagnostic is a narrow demonstration. The separate DECCP political-topic
screen did not produce a controller.

## Qwen3.8-27B studies

The base is **Qwen/Qwen3.8-27B**, official revision
`37561816e66b5b9153b1b64c10968c18c1e6f4a0`, loaded text-only through
Transformers NF4. The roughly 18 GB Ollama/GGUF download is a different
representation and backend and was not the QLoRA base. The official BF16 source
has about 55.6 GB of weights. The 27B work uses a
[separate environment](reproduce.md#separate-qwen38-27b-nf4-environment) from the
4B/7B studies. The registered [evaluation and release plan](qwen38_release_plan.md)
defined three stages, summarized below.

### Base representations

The initial NF4 smoke test saved **17.65 GB** of weights and reached **18.02 GB
peak PyTorch allocated memory** on one A6000 for short prompts; these are not
long-context or training memory estimates. Two short prompts replayed exact
tokens after reload, but a strict one-step cached/full-prefix logit comparison
failed (maximum difference 0.125 at unchanged tolerances), so cache equivalence
is unestablished. All compared arms therefore use the same generation path and
batch size. [Execution record](../results/qwen38_27b_nf4_execution_01.json).

The text-only Q4_K_M conversion (16.74 GB) and a local BF16 GGUF reference
(53.81 GB) passed a two-prompt runtime/tokenizer-parity check; no quality
equivalence follows. A fixed screen covers 32 general multiple-choice, 32 GSM8K
and 35 QASPER development cases per representation. Cross-backend differences
are workflow comparisons, not isolated quantization effects.

### QLoRA adapters

Two adapters were trained independently from the same unadapted NF4 base:
**QASPER paper question answering with evidence** and **PRL-associated physics
paper body to grounded abstract**. Each used one configuration, development
checkpoint selection, task and prompt baselines, general-task retention checks
and fresh-process reload checks. Splits, decoding, software, numeric gates and
resource caps were registered before model runs. Synthetic rank-16 backward
checks passed through 8,192 tokens with 256 supervised tokens.

- **QASPER passed** its fixed text-only task gates: primary Answer F1 0.690
  versus 0.567 for the development-selected prompt; matched retention also
  passed. The baseline reached its original time cap after 395 of 403 questions;
  the remaining eight were completed once under a prospective amendment, and
  the cap failure is preserved in the release evidence. The recommendation is
  limited to the registered custom text-only subset.
- **PRL failed** the locked 40-paper science gates: blinded AI review preferred
  the unadapted base, and higher reference overlap did not establish better
  abstracts. The 40 test papers are new to this project but not guaranteed
  absent from pretraining; the support audit retained 57 training and nine
  development papers. The [adapter](../releases/Qwen3.8-27B-tuneLLM-PRL-Abstract-QLoRA/README.md)
  is public as an experimental negative result.

See the [preflight record](../results/qwen38_science_preflight_01.json), the
[27B research summary](showcase.md#qwen38-27b-quantization-and-qlora) and the
[closeout report](../results/qwen38_science_summary_01.json), which binds the four
quantization/QLoRA package revisions, outcomes and GPU budgets.

### Sarcasm steering

**First study: development null (3.44 GPU-hours).** The hybrid-architecture
port, fresh bank and mechanics checks passed; 90 matched pairs were eligible. On
32 development questions, baseline/prompted sarcasm was 0.00/69.22, while GCAD
coefficients 1/2 scored 0.00/0.19 and produced no answer scoring ≥50.
Coherence and invalid-output gates passed, but neither strength passed the
sarcasm gates. No final evaluation ran and no controller was retained. See the
[execution record](qwen38_sarcasm_execution.md),
[closeout](../results/qwen38_sarcasm_01.json),
[independent review](../results/reviews/qwen38_sarcasm_implementation_review_10.md)
and [prospective design](qwen38_sarcasm_plan.md).

**Follow-up: strong sarcasm with a coherence cost (1.76 GPU-hours).** A
separately registered [design](qwen38_sarcasm_followup_plan.md) compared
instruction-induced activations under identical continuation tokens and tested
fixed strengths 2, 4, 8 and 16 on 32 fresh development questions, with a
random-direction reference at 16. The [follow-up](qwen38_sarcasm_followup_execution.md)
found strong sarcasm at strengths 8/16, but neither met the coherence gates; no
strength qualified and there is no independent final-set validation. The
original null remains its own result.

**Experimental controls.** The [tunable controls](qwen38_sarcasm_release.md) are
public at revision `877e4b51e654e7410f792858e93fee6727d48646`. They preserve the
fixed bank and expose strengths 0–16, with an illustrative default of 8 that
fails the coherence gate. An anonymous download and isolated GPU replay matched
the local runtime exactly; the base came from an earlier pinned anonymous
download and was re-hashed.

All five Qwen3.8-27B packages (four from quantization/QLoRA plus the sarcasm
controls) are public and verified. The
[final 27B closeout](../results/qwen38_project_closeout_02.json) records their
revisions and the unchanged scientific outcomes.

## Gemma 4 31B study

The [Gemma QASPER study](gemma4_qasper_results.md) reused the Qwen QASPER
training and evaluation questions after a [feasibility preflight](gemma4_preflight.md).
The adapter passed every registered task and retention gate, and its
[public package](../releases/Gemma-4-31B-tuneLLM-QASPER-QLoRA/README.md) passed
independent verification. The [short demonstration](short_demonstration.md)
shows recorded Qwen and Gemma answers to the same paper question.

## Where to look

- [Results and saved examples](showcase.md): concise measured findings.
- [Reproduce](reproduce.md): current runnable setup and pinned downloads.
- [Release index](../releases/README.md): current HF revisions, card mirrors and local payloads.
- [Repository layout](../README.md#repository-layout): directory purposes and entry points.
- [Earlier roadmap](project_tracks_history.md) and [planning log](../plan.md): historical decisions.

The experiment records include failed runs and the original acceptance decisions.
The release index records current publication status.
