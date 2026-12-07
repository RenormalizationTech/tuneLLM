# Benchmark summary

[Quantization background](quantization_foundations.md) defines rounding, error,
NF4, memory accounting and what a format comparison can establish.

These measurements compare seven model configurations on fixed subsets. The
4B physics adapter was evaluated with computational metrics.

| Condition | General /128 | Physics /96 | GSM8K /128 | IFEval /32 |
| --- | ---: | ---: | ---: | ---: |
| nf4_base | 85 | 63 | 117 | 24 |
| nf4_adapter | 93 | 67 | 111 | 23 |
| bf16_base | 92 | 63 | 119 | 24 |
| bf16_control | 95 | 64 | 114 | 25 |
| bf16_gguf | 92 | 62 | 119 | 25 |
| q8 | 89 | 61 | 121 | 25 |
| q4 | 89 | 61 | 116 | 24 |

Each condition has 384 items. General and physics use custom subsets of
Massive Multitask Language Understanding (MMLU), scored by likelihood without
worked examples in the prompt. Grade School Math 8K (GSM8K) scoring falls back
to the last number in the response. Instruction-Following Evaluation (IFEval)
uses the official prompt-level strict scoring rules. These measurements cover
subsets of the benchmarks.

Saved NF4 and BF16 Transformers are different workflow representations; GGUF uses llama.cpp with batch one, while Transformers generation uses batch eight. Greedy decoding, non-thinking mode and seed 42 are fixed. GSM8K/IFEval output caps are 512/1024 tokens. Close counts do not establish equivalence or a universal quantization verdict.

The earlier GSM8K adapter experiment reported 121→101/128 under a different
protocol. In this comparison, the physics adapter went from 117 to 111 correct
math answers out of 128. The adapter also assigned higher likelihood to held-out
paper text. Writing quality was outside the scope of these measurements.

The JSON companion records exact dataset/scorer revisions, evaluated implementation commits and hashes, published GGUF weight hashes, paired fixed/broken counts and exploratory unadjusted McNemar tests. Equal totals and nonsignificant tests are not equivalence findings. IFEval language-detection random-state sensitivity further limits close comparisons.

The [release catalog](../releases/README.md) links the published artifacts and
their verified revisions.
