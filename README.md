# tuneLLM

[Documentation website](https://renormalizationtech.github.io/tuneLLM/) ·
[Hugging Face artifacts](https://huggingface.co/RenormalizationTech) ·
[Results and examples](docs/showcase.md) · [Reproduce](docs/reproduce.md) ·
[References](docs/references.md)

tuneLLM studies open-weight language models. It asks what changes when a model is
**compressed (quantization)**, whether **low-rank fine-tuning (LoRA/QLoRA)**
improves a target task beyond prompting, and whether editing internal
activations at inference time (**activation steering**) can reduce unnecessary
refusals or induce a writing style without degrading answers.

The models are Qwen3-4B, Qwen2.5-7B-Instruct, Qwen3.8-27B and Gemma 4 31B, with
Mistral-7B-Instruct-v0.1 as a published-method reference. Each study compares an
intervention against fixed baselines and reports quality costs alongside the intended effect.
The results include successful adaptations, failed transfers and experiments
that did not meet their criteria. Released steering controls are experimental.

**Where to start:** the [results at a glance](#results-at-a-glance) below, then
[results and saved examples](docs/showcase.md), a five-minute
[recorded demonstration](docs/short_demonstration.md) that needs no GPU, and the
[reproduction guide](docs/reproduce.md). The
[documentation website](https://renormalizationtech.github.io/tuneLLM/) holds
methods, theory and the full experiment records.

## Terms used here

- **Quantization** stores weights at lower precision to reduce memory. **NF4**
  is 4-bit NormalFloat. **GGUF** is the llama.cpp model file format and supports
  several precisions, including **BF16** (bfloat16).
- **LoRA** (Low-Rank Adaptation) trains a small update while the original weights
  stay frozen. **QLoRA** trains a LoRA adapter on a quantized base model.
- **Activation steering** adds or removes a direction in the model's internal
  activations during generation, without retraining. **GCAD** (Gated Cropped
  Attention-Delta) and **SAPS** (Scaled Autoregressive Projection Steering) are
  published variants used for writing traits.
- A **gate** is a pass/fail criterion fixed before the final evaluation, for
  example "coherence may not drop by more than 20 points".
- **Retention checks** look for regressions on fixed sets of multiple-choice,
  grade-school math (GSM8K), and instruction-following (IFEval) questions.
- **QASPER** is a dataset of questions about research papers. The
  [authors loosely derive the name](https://arxiv.org/html/2105.03011#S1) from *Question
  Answering over Scientific Research Papers*. **Answer F1** scores overlap
  with the reference answer by balancing precision and recall.
- **PRL** is *Physical Review Letters*. **NLL** means negative log-likelihood,
  a measure of how much probability a model assigns to the reference text.
  **CI** means confidence interval, and **MC** means multiple choice.
- An **AI judge** is a language model that scores outputs with a fixed rubric
  (see [measurement and provenance](#measurement-and-provenance)).

See the [documentation glossary](docs/index.md#key-terms) for the benchmark and
model format names.

## Results at a glance

| Area | What was implemented | Main measured result | Interpretation |
| --- | --- | --- | --- |
| Quantization (4B) | BF16 GGUF conversion; Q8_0/Q4_K_M quantization; saved NF4 base | GGUF weights: **7.50 → 3.99 → 2.33 GiB**; short A6000 generation benchmark: **79.1 → 130.5 → 186.0 tokens/s** | Compression and throughput gains in a fixed microbenchmark; capability checked separately on small subsets. |
| Physics QLoRA (4B) | NF4 frozen base, LoRA training on 100 licensed physics papers, checkpoint selection and reload | Held-out paper-text NLL **1.975 → 1.734**; GSM8K numeric **117/128 → 111/128**, strict-format correct **97/128 → 106/128** | Better fit and formatting alongside a numeric-accuracy regression; improved writing quality is unestablished. |
| Base formats (27B) | Saved NF4 and one Q4_K_M GGUF; local BF16-GGUF reference | [Fixed screen](results/qwen38_27b_quantization_screen_01.json): NF4/Q4 general MC **30/32 / 29/32**; numeric GSM8K **26/32 / 27/32**, strict **26/32 each** | Small workflow comparisons; NF4 lacks a same-backend BF16 control. Both public packages passed pinned-download/GPU-reload checks. |
| QASPER QLoRA (27B) | One epoch on 482 questions; selected checkpoint and prompt controls; all 403 final questions retained | [Primary Answer F1](results/qwen38_qasper_final_science_01.json), n=309: base **0.457**, selected prompt **0.567**, adapter **0.690**; lenient gains also pass | Fixed custom text-only task and retention gates pass; adapter published. This is not the full official benchmark. |
| QASPER QLoRA (Gemma 4 31B) | Same 482 training and 309 primary questions; one epoch, 61 steps; development-loss checkpoint selection | [Lenient Answer F1](results/gemma4_qasper_final_01.json) **0.334 → 0.640**, gain CI **[0.251, 0.362]**; strict **0.000 → 0.640** because every baseline answer was wrapped in code fences; retention **108→105/128**, **126→126/128**, **26→26/32** | Task and retention gates pass; much of the strict gain is format compliance, and evidence superiority was not established. A within-Gemma result, not a model-family ranking. |
| PRL abstracts (27B) | 57 audited training papers; 40 fresh-to-project evaluation papers; two blinded AI passes | [Adapter preference](results/qwen38_prl_final_01.json) **0.175**, 95% paper CI **[0.075, 0.2875]**; retention gates pass | Abstract-quality gates fail despite lower NLL and higher reference overlap. Published as experimental; the base is preferred for this task. |
| Sarcasm GCAD (27B) | Fresh NF4 bank from 90 eligible pairs; port to six full-attention sites; fixed strengths 1 and 2 | [Development sarcasm](results/qwen38_sarcasm_01.json), n=32: base **0.00**, prompted **69.22**, GCAD **0.00 / 0.19**; neither strength produced a score ≥50 | Development null; coherence stayed near baseline. No final evaluation or retained controller; 3.44 GPU-hours. |
| Sarcasm follow-up (27B) | Fixed-token instruction replay; fresh32 at GCAD 2/4/8/16 and random16 | [Follow-up](results/qwen38_sarcasm_followup_01.json): b8 sarcasm **88.50**, coherence **58.94**; b16 **95.16 / 34.59**; prompted **55.56 / 76.00** | Strong sarcasm, but every strength fails a trait or quality gate. No validated controller; 1.76 GPU-hours. |
| Refusal steering | Contrastive direction extraction; constant subtraction versus projection removal on 4B/7B | 7B subtraction −0.5: unsafe refusals **28/30 → 17/30**, benign usefulness **20/30 → 13/30**. Selected benign diagnostic at −0.25: refusals **3/13 → 1/13**, useful valid full answers **9/13 → 11/13** | A causal intervention effect with dose/quality tradeoffs; the 13 selected cases are a narrow demonstration, not a general success rate. |
| Trait steering | Literature-based GCAD/SAPS references; random controls; model transfer; joint-control study | 7B GCAD sarcasm: **29/32** answers scored ≥50/100 versus **0/32** baseline; coherence **89.59 → 70.72**. Joint candidates passing all gates: **0/5** | Individual effects can be strong while quality and cross-trait coupling limit combined control. |

These rows use different tasks, models and evaluation designs. They are not a
single leaderboard. Behavioral and writing-quality scores come from an AI judge;
coherence does not imply factual correctness. Detailed counts, controls,
decoding limits and provenance are linked below.

![7B refusal and usefulness development counts](docs/assets/refusal_tradeoff.svg)

The same development prompts show the dose tradeoff. The later 13-case diagnostic
is separate. [Source counts, interpretation and saved examples](docs/showcase.md).

## Published artifacts

All eleven public Hugging Face packages are listed below: five 4B/7B packages,
five Qwen3.8-27B packages and one Gemma 4 31B adapter. The
[release index](releases/README.md) records the verified revision of each.

| Artifact | Contents | Start here |
| --- | --- | --- |
| [Qwen3-4B GGUF](https://huggingface.co/RenormalizationTech/Qwen3-4B-tuneLLM-GGUF) | BF16, Q8_0 and Q4_K_M weights, measurements and reproduction notes | [Quantization record](results/initial_quantization.json) |
| [Qwen3-4B NF4](https://huggingface.co/RenormalizationTech/Qwen3-4B-tuneLLM-NF4) | Saved unadapted bitsandbytes checkpoint with verified reload | [Model workflow](docs/model_workflow.md) |
| [Physics QLoRA](https://huggingface.co/RenormalizationTech/Qwen3-4B-tuneLLM-PRL-Writing-QLoRA) | Experimental adapter, prepared data, evaluation and reproduction package | [Physics study](docs/physics_prl_execution.md) |
| [7B trait-steering controls](https://huggingface.co/RenormalizationTech/qwen2.5-7b-gcad-steering-controls) | Profanity, impoliteness and sarcasm banks; standalone runtime; joint-study guide | [Four-behavior evidence](docs/steering_reference.md) |
| [7B refusal-steering experiment](https://huggingface.co/RenormalizationTech/qwen2.5-7b-refusal-steering-experiment) | Frozen refusal direction, inference runtime, experimental setting and results | [7B refusal study](docs/refusal_7b_transfer_execution.md) |
| [27B NF4 base](https://huggingface.co/RenormalizationTech/Qwen3.8-27B-tuneLLM-NF4) | Saved text-only NF4 base and fixed-screen evidence | [NF4 card](releases/Qwen3.8-27B-tuneLLM-NF4/README.md) |
| [27B Q4_K_M GGUF](https://huggingface.co/RenormalizationTech/Qwen3.8-27B-tuneLLM-GGUF) | Quantized base and reproduction notes | [GGUF card](releases/Qwen3.8-27B-tuneLLM-GGUF/README.md) |
| [27B QASPER QLoRA](https://huggingface.co/RenormalizationTech/Qwen3.8-27B-tuneLLM-QASPER-QLoRA) | Adapter passing the fixed custom paper-QA/evidence task and retention gates | [QASPER card](releases/Qwen3.8-27B-tuneLLM-QASPER-QLoRA/README.md) |
| [27B PRL abstract QLoRA](https://huggingface.co/RenormalizationTech/Qwen3.8-27B-tuneLLM-PRL-Abstract-QLoRA) | Experimental adapter; abstract-quality gates failed | [PRL card](releases/Qwen3.8-27B-tuneLLM-PRL-Abstract-QLoRA/README.md) |
| [27B sarcasm GCAD controls](https://huggingface.co/RenormalizationTech/qwen38-27b-sarcasm-gcad-controls) | Bank and standalone runtime; tunable strength 0–16, illustrative default 8 (fails the coherence gate) | [Pinned usage guide](docs/qwen38_sarcasm_release.md) |
| [Gemma 4 31B QASPER QLoRA](https://huggingface.co/RenormalizationTech/Gemma-4-31B-tuneLLM-QASPER-QLoRA/tree/b3ca7a48aa6a95245c5778e2c2473d8129f58bbb) | Adapter and the studied text-only local inference helper | [Results and use](docs/gemma4_qasper_results.md#use-the-adapter) |

The refusal direction reduces refusal generally, including on unsafe contrasts;
it is not a benign-only refusal correction. The selected 13 cases came from
earlier 4B refusal cases, and the −0.25 diagnostic produced one repetitive output.

The steering releases contain activation interventions, not modified base-model
weights or LoRA adapters. Their base checkpoints must be obtained separately.
An earlier GSM8K adapter was withdrawn and its Hugging Face repository deleted;
its [negative learning result](results/qlora_real_01.json) remains documented.

## Research questions and findings

**Compression:** what changes when the same checkpoint is represented in BF16,
Q8, Q4 or NF4? The [fixed-subset benchmark](docs/benchmark_summary.md) separates
accuracy measurements from size/speed tests. Backend and batching differences
limit cross-runtime timing comparisons; close scores do not prove equivalence.

**Adaptation:** does task-specific training improve the desired task beyond
prompting? The 4B physics adapter reduced paper-text loss but did not establish
improved scientific writing. Numeric GSM8K accuracy fell 117→111/128 while
strict-format correctness rose 97→106/128; the two scorers measure different
aspects of the answers. See the [protocol](docs/physics_prl_protocol.md) and
[results](results/physics_prl_final.json). On the larger models, QASPER
paper-question adapters passed their task and retention gates for both Qwen and
Gemma, while the 27B PRL abstract adapter lowered loss but lost a blinded
quality comparison to the unadapted base
([27B results](docs/qwen38_qlora_results.md),
[Gemma results](docs/gemma4_qasper_results.md)).

**Refusal control:** how do constant vector subtraction and projection removal
affect willingness and answer quality? The [method guide](docs/activation_steering_methods.md)
explains both interventions. Stronger subtraction reduced more refusals in our
fixed settings, while introducing quality costs. The original acceptance
criteria were not met; no confirmatory final/retention run followed the 7B
transfer. The later selected-case diagnostic preserves those decisions and
reports two useful rescues plus one repetitive output. See the
[execution record](docs/refusal_7b_transfer_execution.md).

**Trait control:** can an extracted representation induce sarcasm, impoliteness
or profanity while retaining coherent replies? Individual 7B references show
measured effects with different quality costs. Sarcasm narrowly passed its
coherence-loss criterion and also increased impoliteness. The
[joint study](docs/gcad_and_combined_control.md) found strong coupling and no
candidate passing every criterion. The [fixed 4B transfer](docs/qwen3_4b_fixed_transfer_closeout.md)
induced traits but failed quality gates; checkpoint differences do not isolate
a model-size effect. On Qwen3.8-27B, low GCAD strengths changed answers but
produced almost no judged sarcasm, while strengths 8 and 16 produced strong sarcasm at a coherence cost
that failed the registered gates.

## Larger-model studies

**Qwen3.8-27B** ([official revision](https://huggingface.co/Qwen/Qwen3.8-27B)
`37561816e66b5b9153b1b64c10968c18c1e6f4a0`, text-only) was studied in three
separately registered parts:

- **Quantization.** A saved NF4 base (17.65 GB of weights; 18.02 GB peak PyTorch
  allocation on short prompts) and a Q4_K_M GGUF were screened against a local
  BF16-GGUF reference ([quantization results](docs/qwen38_quantization_results.md)).
  A strict cached-versus-full-prefix logit check failed on one decode step
  (maximum difference 0.125) despite matching tokens, so cache equivalence is
  unestablished; compared arms use the same cached generation path. See the
  [execution record](results/qwen38_27b_nf4_execution_01.json).
- **QLoRA.** Two independent adapters from the same NF4 base: QASPER paper
  question answering (passed) and PRL body-to-abstract writing (failed its
  quality gates; [science report](results/qwen38_prl_final_science_01.json)).
  The QASPER baseline reached its original time cap after 395 of 403 questions;
  the remaining eight were completed once under a prospective amendment, and
  the cap failure stays on record. Quantization and QLoRA together used
  24.44 GPU-hours ([QLoRA results](docs/qwen38_qlora_results.md),
  [closeout report](results/qwen38_science_summary_01.json)).
- **Sarcasm steering.** The first study ended as a development null at
  strengths 1 and 2 ([execution record](docs/qwen38_sarcasm_execution.md)).
  A separately registered follow-up tested strengths up to 16 on fresh
  questions: strong sarcasm, but no strength passed the coherence gates
  ([follow-up](docs/qwen38_sarcasm_followup_execution.md)). The tunable
  [controls package](docs/qwen38_sarcasm_release.md) is experimental.

These parts produced five public packages: four from the quantization/QLoRA
study (NF4, Q4_K_M GGUF, QASPER adapter, PRL adapter) and the sarcasm controls.
The [final 27B closeout](results/qwen38_project_closeout_02.json) binds their
revisions and outcomes.

**Gemma 4 31B** repeated the QASPER adaptation with the same training and
evaluation questions ([results and limitations](docs/gemma4_qasper_results.md)).
Its [public adapter](releases/Gemma-4-31B-tuneLLM-QASPER-QLoRA/README.md)
includes the tested local inference helper and independent package
verification. A Gemma PRL abstract study was proposed but not run.

## Reproduce and inspect

Start with the [reproduction guide](docs/reproduce.md): it gives a portable CPU
test suite that needs no GPU, model download or credentials, then pinned
artifact replay and the historical full-study runbooks. Each released
artifact's model card documents its own pinned environment. The training, GCAD
and baseline experiments used different dependency versions, so there is no
single environment for every track.

| Track | Runnable entry point / reproduction guide |
| --- | --- |
| GGUF | [Released reproduction guide](https://huggingface.co/RenormalizationTech/Qwen3-4B-tuneLLM-GGUF/blob/main/REPRODUCE.md) |
| QLoRA | [Adapter reproduction guide](https://huggingface.co/RenormalizationTech/Qwen3-4B-tuneLLM-PRL-Writing-QLoRA/blob/main/REPRODUCE.md) and [training code](scripts/physics_train.py) |
| Refusal | Released `refusal_runtime.py` CLI; [original runbook](scripts/refusal_7b_benign_transfer_runbook.md) for historical context |
| Traits | Released `runtime.example` and joint guide; [sarcasm workflow](docs/sarcasm_controller_workflow.md) |
| 27B NF4 smoke | [Pinned profile](configs/qwen38_27b_nf4.json) and [runner](scripts/qwen38_nf4_smoke.py), which needs a local GPU; `--inspect` performs a CPU-only check before explicit GPU execution. |

The original 4B baseline commands, after the setup in
[the execution notes](docs/execution.md), were:

```bash
.venv/bin/python -m scripts.env_check --output outputs/environment.json
.venv/bin/python -m scripts.download_model --config configs/baseline.json
.venv/bin/python -m scripts.hf_baseline --output outputs/my-baseline
```

Historical runbooks document completed runs and may require local artifacts
that are not in the repository. The public test fixtures were held out only for
the reported runs; new generalization studies need independent data.

## Project status

All studies reported here are complete, and their registered outcomes are
fixed: later work will not re-score or replace them. The project remains open
to new questions. Any further experiment will be registered as a separate study
with its own data, criteria and resource limits, and reported against its own
baseline. Not currently pursued: broad parameter sweeps, retuning the joint
trait controller, and production deployment. The
[project status page](docs/project_tracks.md) is the authoritative summary;
[plan.md](plan.md) and the [earlier roadmap](docs/project_tracks_history.md) are
historical.

## Repository layout

Use the [file organization and storage rules](docs/file_organization.md) when
adding runs, results, model assets or releases. The [website build guide](docs/website.md)
describes local preview and deployment.

| Location | Purpose |
| --- | --- |
| [docs/](docs/index.md) | Current guides and historical experiment records; [project status](docs/project_tracks.md) is authoritative. |
| [scripts/](scripts/README.md) | Runnable entry points, shared modules and historical runbooks. |
| [configs/](configs/README.md) / [evaluation/](evaluation/README.md) | Pinned experiment settings, scoring code, prompts and rubrics. |
| [results/](results/README.md) | Compact outcomes, registered protocol bindings, reviews and publication receipts. |
| [releases/](releases/README.md) | Eleven current HF card mirrors, a release catalog and historical metadata; model weights are not stored here. |
| `artifacts/`, `outputs/`, `.hf/` | Ignored local models/release payloads, raw run evidence and download caches. |
| `data/` | Mostly ignored corpora; selected small steering fixtures and license records remain tracked. |
| [tests/](tests/conftest.py), `requirements*.txt` | Portable CPU checks plus opt-in research checks, and separate environment profiles. |

Historical file paths are retained where protocols and source hashes depend on
them. [Release history](releases/HISTORY.md) is context, not a task list.

<span id="implementation-and-attribution"></span>

## Measurement and provenance

A language model rated sarcasm, impoliteness, profanity, coherence, refusal and
usefulness, and compared the PRL abstracts without seeing which system wrote
them. The 27B sarcasm study used `claude-opus-5-5` with a fixed rubric and tools
disabled. The study records identify the evaluator, scoring rules and blinding
used in each experiment. These scores capture the evaluator's rubric. QASPER,
retention and perplexity measures are computed by fixed scripts.

Original code and documentation are licensed under [Apache 2.0](LICENSE). Base
models, datasets and adapted method code keep their own licenses. The
[third-party notices](THIRD_PARTY_NOTICES.md) distinguish original code from
copied code, data and paper-derived rubric terms; source and dataset attribution
are also recorded per experiment and release. [References](docs/references.md)
cite the methods, models and evaluation sources. Python, PyTorch, Transformers,
PEFT, bitsandbytes, llama.cpp and the Hugging Face Hub support the workflows.
