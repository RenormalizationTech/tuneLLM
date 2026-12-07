# tuneLLM research documentation

**Quantization, LoRA/QLoRA and activation steering of open-weight language models.**

tuneLLM studies how to make language models smaller, adapt them to specific
tasks, and change how they answer without retraining. The experiments compare
each change with the original model or a prompting baseline. They report where
answers improved, where quality dropped, and which experiments failed to meet
their criteria. See [Key terms](#key-terms) for the method and benchmark names.

## Find what you need

| Destination | Contents |
| --- | --- |
| [Short demonstration](short_demonstration.md) | A five-minute recorded comparison of QASPER adaptation and tunable sarcasm; no GPU needed. |
| [Results and examples](showcase.md) | Main findings, study limitations and saved responses. |
| Quantization | [4B measurements](benchmark_summary.md) and [27B NF4/Q4_K_M results](qwen38_quantization_results.md). |
| LoRA and QLoRA | [4B physics results](physics_prl_execution.md), [27B QASPER/PRL adapters](qwen38_qlora_results.md), and [Gemma 4 31B QASPER](gemma4_qasper_results.md). |
| [Release catalog](../releases/README.md) | All eleven public packages, model cards and pinned Hugging Face revisions. |
| [Reproduce](reproduce.md) | CPU checks, loading instructions and separate runtime environments. |
| [Project status](project_tracks.md) | Completed studies, their outcomes and what is not currently pursued. |
| [Theoretical background](learning_foundations.md) | Formulations, assumptions and primary references underlying the methods and implementation choices. |

Use the sidebar to switch topics or search. On a phone, open **Menu** to view
the same navigation. The research pages link to the underlying records on GitHub.

## Key terms

- **Quantization** stores model weights at lower precision to reduce memory use.
  **NF4** is 4-bit NormalFloat. **BF16** is the 16-bit bfloat16 representation.
  **GGUF** is a model file format used by llama.cpp. It can store weights at
  several precisions. **Q4_K_M** is a GGUF quantization preset that uses mostly
  4-bit weights.
- **LoRA** (Low-Rank Adaptation) trains additional weights called an *adapter*.
  **QLoRA** trains a LoRA adapter on a quantized base model.
- **Activation steering** changes the model's internal signals as it generates
  an answer. **GCAD** (Gated Cropped Attention-Delta) adds a learned attention
  change scaled separately for each token. **SAPS** (Scaled Autoregressive
  Projection Steering) recomputes its edit during generation to move an
  activation toward a target projection.
- **QASPER** is a question-answering dataset based on research papers. The
  [authors loosely derive the name](https://arxiv.org/html/2105.03011#S1) from *Question
  Answering over Scientific Research Papers*. **Answer F1** scores overlap
  with reference answers by balancing precision and recall.
- **PRL** is *Physical Review Letters*, the journal associated with the papers
  used in the physics abstract studies.
- **Evaluation benchmarks.** **MMLU** (Massive Multitask Language Understanding)
  contains multiple-choice questions across subjects. **GSM8K** (Grade School
  Math 8K) contains math word problems. **IFEval** (Instruction-Following
  Evaluation) checks whether responses follow verifiable instructions.
- A **gate** is a preset pass/fail criterion. **Retention checks** look for drops
  in performance on other tasks after adaptation.
- **NLL** (negative log-likelihood) measures how much probability a model
  assigns to the reference text. Lower values mean a better fit to that text.
  **CI** means confidence interval. **MC** means multiple choice.
- An **AI judge** is a language model that rates answers using written scoring
  rules. The steering and abstract studies identify where those ratings were
  used. See [measurement and provenance](../README.md#measurement-and-provenance).

In model names, **B** denotes billions of parameters. **GPU** means graphics
processing unit, and **CPU** means central processing unit. **HF** refers to
Hugging Face, which hosts the published artifacts.

The implementation guides also use **FP32** (32-bit floating point), **PEFT**
(parameter-efficient fine-tuning), and **CLI** (command-line interface).
Attention terms include **KV cache** (key–value cache), **GQA** (grouped-query
attention), **RoPE** (rotary position embeddings), and **SDPA** (scaled
dot-product attention). See [attention and the residual stream](learning_foundations.md#attention-and-the-residual-stream)
for the underlying mechanics.

## Research tracks

| Track | Question | Main evidence |
| --- | --- | --- |
| Quantization | What changes when a model is compressed? | [4B fixed-subset comparisons](benchmark_summary.md) and [27B NF4/Q4_K_M screen](qwen38_quantization_results.md). |
| LoRA and QLoRA | Does adaptation improve the task beyond prompting, and what else changes? | [4B physics training](physics_prl_execution.md); [27B QASPER gain and PRL quality failure](qwen38_qlora_results.md); [Gemma 4 31B QASPER gain](gemma4_qasper_results.md), with fixed task and retention checks. |
| Refusal steering | How does changing activations affect refusals and answer usefulness? | [Fixed subtraction and projection removal](activation_steering_methods.md), [mathematical background](refusal_foundations.md), and [7B results](refusal_7b_transfer_execution.md). |
| Trait steering | Can internal interventions change style while preserving coherent answers? | [Mathematical methods used in the project](trait_foundations.md#how-we-applied-these-methods), [results by model and trait](steering_reference.md), and [27B sarcasm results](qwen38_sarcasm_results.md). |

![7B refusal steering development counts](assets/refusal_tradeoff.svg)

The figure separates refusal reduction from answer usefulness. These are
AI-judged development counts; the weaker-dose candidate was graded in a separate
packet from the reused baseline. The later selected-case diagnostic is a
separate result. [Figure data, interpretation and examples](showcase.md).

## Main findings

- **QLoRA.** Both paper-question adapters improved Answer F1 on a custom
  QASPER subset. Qwen3.8-27B rose from 0.567 with a development-selected prompt
  to 0.690. Gemma 4 31B rose from 0.334 to 0.640 when scoring allowed answers
  wrapped in Markdown code blocks. Strict scoring rejected all such baseline
  outputs. In the 27B physics abstract study, the automated evaluator preferred
  the base model in the blinded comparison.
- **Quantization:** 4B GGUF compression gave large size and throughput gains on
  a fixed microbenchmark; 27B NF4 and Q4_K_M scored similarly on a small screen,
  without a same-backend BF16 control.
- **Steering:** refusal subtraction reduced refusals but also reduced
  usefulness and acted on unsafe requests too. Trait steering produced strong
  sarcasm on 7B and, at high strength, on 27B, but with coherence costs; no
  tested 27B strength passed every gate, and no joint 7B controller qualified.

<a id="a-short-reading-path"></a>

## Suggested reading

1. [Results and examples](showcase.md): measured findings, limitations and two selected saved responses.
2. [Short demonstration](short_demonstration.md): recorded answers on one QASPER question and at several sarcasm strengths.
3. [Theoretical background](learning_foundations.md): notation, objectives and evaluation principles.
4. [Refusal steering methods](activation_steering_methods.md): the equations and implementation choices for both interventions.
5. [Trait steering methods](trait_foundations.md#how-we-applied-these-methods): how the project used contrastive directions, projection feedback and attention-output edits.
6. [Reproduce](reproduce.md): portable CPU tests, pinned inference bundles and separate environments.
7. [Methods and references](references.md): published approaches and source attribution.

## Published artifacts

Eleven packages are public on [Hugging Face](https://huggingface.co/RenormalizationTech):

- **Qwen3-4B:** [GGUF](https://huggingface.co/RenormalizationTech/Qwen3-4B-tuneLLM-GGUF) (BF16, Q8_0, Q4_K_M), [NF4 base](https://huggingface.co/RenormalizationTech/Qwen3-4B-tuneLLM-NF4) and the experimental [physics QLoRA adapter](https://huggingface.co/RenormalizationTech/Qwen3-4B-tuneLLM-PRL-Writing-QLoRA) with prepared data.
- **Qwen2.5-7B:** [trait-steering controls](https://huggingface.co/RenormalizationTech/qwen2.5-7b-gcad-steering-controls) and the [refusal-steering experiment](https://huggingface.co/RenormalizationTech/qwen2.5-7b-refusal-steering-experiment).
- **Qwen3.8-27B:** [NF4 base](https://huggingface.co/RenormalizationTech/Qwen3.8-27B-tuneLLM-NF4), [Q4_K_M GGUF](https://huggingface.co/RenormalizationTech/Qwen3.8-27B-tuneLLM-GGUF), [QASPER adapter](https://huggingface.co/RenormalizationTech/Qwen3.8-27B-tuneLLM-QASPER-QLoRA), experimental [PRL abstract adapter](https://huggingface.co/RenormalizationTech/Qwen3.8-27B-tuneLLM-PRL-Abstract-QLoRA) and experimental [sarcasm controls](https://huggingface.co/RenormalizationTech/qwen38-27b-sarcasm-gcad-controls).
- **Gemma 4 31B:** [QASPER adapter](https://huggingface.co/RenormalizationTech/Gemma-4-31B-tuneLLM-QASPER-QLoRA) with its tested local inference helper.

The [release catalog](../releases/README.md) records the verified revision of
each package. Steering bundles contain activation directions and runtimes, not
model weights; their upstream base weights are obtained separately.

## Project status and historical records

All studies listed here are complete and their registered outcomes are fixed.
The project remains open to new questions, which would be registered as separate
studies and would not change these results. The
[project status](project_tracks.md) page summarizes each study and what is not
currently pursued.

The [research records on GitHub](https://github.com/RenormalizationTech/tuneLLM/tree/main/docs)
contain the original protocols, closeouts and execution notes. The
[reproduction guide](reproduce.md) explains which checks and released artifacts
can be used from a fresh checkout.

For source and data terms, read the [third-party notices](../THIRD_PARTY_NOTICES.md)
and [references](references.md).
