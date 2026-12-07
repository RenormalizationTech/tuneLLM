# Published artifacts and local storage

Eleven packages are public. This directory holds their model cards and
publication metadata. Download model weights from their Hugging Face repositories.
[catalog.json](catalog.json) records exact revisions, card hashes, payload paths,
result records and publication receipts.

## Current public releases

| Package | Card mirror | Verified public HF revision |
| --- | --- | --- |
| [4B GGUF](https://huggingface.co/RenormalizationTech/Qwen3-4B-tuneLLM-GGUF) | [README](Qwen3-4B-tuneLLM-GGUF/README.md) | [`0eac4f68f6dea4adc22ba432165f4af9e94715b6`](https://huggingface.co/RenormalizationTech/Qwen3-4B-tuneLLM-GGUF/tree/0eac4f68f6dea4adc22ba432165f4af9e94715b6) |
| [4B NF4 base](https://huggingface.co/RenormalizationTech/Qwen3-4B-tuneLLM-NF4) | [README](Qwen3-4B-tuneLLM-NF4/README.md) | [`06acb6bf0d2ff619a6fe740704a8bf822c154686`](https://huggingface.co/RenormalizationTech/Qwen3-4B-tuneLLM-NF4/tree/06acb6bf0d2ff619a6fe740704a8bf822c154686) |
| [Physics QLoRA](https://huggingface.co/RenormalizationTech/Qwen3-4B-tuneLLM-PRL-Writing-QLoRA) | [README](Qwen3-4B-tuneLLM-PRL-Writing-QLoRA/README.md) | [`5607d4c549e19908366896e929f98d623d26850f`](https://huggingface.co/RenormalizationTech/Qwen3-4B-tuneLLM-PRL-Writing-QLoRA/tree/5607d4c549e19908366896e929f98d623d26850f) |
| [7B trait controls](https://huggingface.co/RenormalizationTech/qwen2.5-7b-gcad-steering-controls) | [README](qwen2.5-7b-gcad-steering-controls/README.md) | [`2f44888870b1fe86ce64884ec906175c00b8b0ad`](https://huggingface.co/RenormalizationTech/qwen2.5-7b-gcad-steering-controls/tree/2f44888870b1fe86ce64884ec906175c00b8b0ad) |
| [7B refusal experiment](https://huggingface.co/RenormalizationTech/qwen2.5-7b-refusal-steering-experiment) | [README](qwen2.5-7b-refusal-steering-experiment/README.md) | [`d490c0fa030d5636590a630035523b249b453551`](https://huggingface.co/RenormalizationTech/qwen2.5-7b-refusal-steering-experiment/tree/d490c0fa030d5636590a630035523b249b453551) |
| [27B NF4 base](https://huggingface.co/RenormalizationTech/Qwen3.8-27B-tuneLLM-NF4) | [README](Qwen3.8-27B-tuneLLM-NF4/README.md) | [`586bb02218d196f485c321bbde3348677c63fc6a`](https://huggingface.co/RenormalizationTech/Qwen3.8-27B-tuneLLM-NF4/tree/586bb02218d196f485c321bbde3348677c63fc6a) |
| [27B GGUF](https://huggingface.co/RenormalizationTech/Qwen3.8-27B-tuneLLM-GGUF) | [README](Qwen3.8-27B-tuneLLM-GGUF/README.md) | [`b4351e7d6f521b71cb3842116cdff3cae00d7317`](https://huggingface.co/RenormalizationTech/Qwen3.8-27B-tuneLLM-GGUF/tree/b4351e7d6f521b71cb3842116cdff3cae00d7317) |
| [27B PRL abstract QLoRA](https://huggingface.co/RenormalizationTech/Qwen3.8-27B-tuneLLM-PRL-Abstract-QLoRA) | [README](Qwen3.8-27B-tuneLLM-PRL-Abstract-QLoRA/README.md) | [`3bb77b924555bdcc9f92b9c4aa6cf32d63340fbc`](https://huggingface.co/RenormalizationTech/Qwen3.8-27B-tuneLLM-PRL-Abstract-QLoRA/tree/3bb77b924555bdcc9f92b9c4aa6cf32d63340fbc) |
| [27B QASPER QLoRA](https://huggingface.co/RenormalizationTech/Qwen3.8-27B-tuneLLM-QASPER-QLoRA) | [README](Qwen3.8-27B-tuneLLM-QASPER-QLoRA/README.md) | [`95359154d2b9d94914977462e559c409c1f549c6`](https://huggingface.co/RenormalizationTech/Qwen3.8-27B-tuneLLM-QASPER-QLoRA/tree/95359154d2b9d94914977462e559c409c1f549c6) |
| [Gemma 4 31B QASPER QLoRA](https://huggingface.co/RenormalizationTech/Gemma-4-31B-tuneLLM-QASPER-QLoRA) | [README](Gemma-4-31B-tuneLLM-QASPER-QLoRA/README.md) | [`b3ca7a48aa6a95245c5778e2c2473d8129f58bbb`](https://huggingface.co/RenormalizationTech/Gemma-4-31B-tuneLLM-QASPER-QLoRA/tree/b3ca7a48aa6a95245c5778e2c2473d8129f58bbb) |
| [27B sarcasm GCAD controls](https://huggingface.co/RenormalizationTech/qwen38-27b-sarcasm-gcad-controls) | [README](qwen38-27b-sarcasm-gcad-controls/README.md) | [`877e4b51e654e7410f792858e93fee6727d48646`](https://huggingface.co/RenormalizationTech/qwen38-27b-sarcasm-gcad-controls/tree/877e4b51e654e7410f792858e93fee6727d48646) |

The [Gemma QASPER package](Gemma-4-31B-tuneLLM-QASPER-QLoRA/README.md) has
[public verification](../results/gemma4_qasper_public_verification_01.json) of a fresh anonymous
adapter download and offline exact reload/replays. Its pinned Google base cache
was reused and content-hash verified, not freshly downloaded.

The four 27B base/adapter entries include anonymous full-file download verification and GPU reload checks.
Their catalog entries distinguish the tested model commit from the later metadata-only
verification commit; runtime file hashes are unchanged.

The separate [27B sarcasm controls](../docs/qwen38_sarcasm_release.md) contain the
steering vectors and code needed to use them. Strength is adjustable from 0 to
16. The example setting of 8 failed the coherence criterion. The anonymous
download reproduced the staged package's recorded GPU replay. The check reused
the previously downloaded base model and verified its file hashes.
[Public verification](../results/qwen38_sarcasm_public_verification_01.json)
records the exact revision, inventory and replay receipts.

## What lives where

- `releases/<HF-repo>/README.md`: tracked current card mirror for every public package.
- `artifacts/releases/<HF-repo>/`: ignored local copy containing every published file
  at the catalog revision. Local tooling/cache extras are excluded from that claim.
- `.hf/hub/`: upstream model snapshots, separate from our releases.
- `outputs/`: experiment evidence, old staging, metadata backups and verification details.

The two 7B packages contain activation banks/directions and runtimes. Obtain
their pinned base checkpoint separately; they are not full 7B model weights.
The original 27B NF4 checkpoint remains at `artifacts/qwen38-27b-nf4-01/`;
its public release payload is separately indexed under `artifacts/releases/`.
The 27B PRL abstract adapter is public as an experimental negative result, with
complete task and retention evaluation. The QASPER adapter is public after passing
the fixed custom text-only task and retention gates; its baseline cap failure
and completion amendment remain disclosed.

Per-folder metadata differs because it was captured at different release times;
a card-only tracked folder is intentional. Original licenses, export manifests,
provenance and dependency pins remain historical snapshots. Their README hashes
may describe the original card; use the catalog/card-polish receipt for current
card identity. The new 27B verification receipts bind the current cards and inventories.
Do not treat an old manifest as a new upload instruction.

## Retired release

The [GSM8K QLoRA card](Qwen3-4B-tuneLLM-GSM8K-QLoRA/README.md) is retained as
historical evidence. Its HF repository was deleted after verified archival; it
is excluded from the active releases. The local payload remains under
`artifacts/releases/Qwen3-4B-tuneLLM-GSM8K-QLoRA/`, and revision snapshots under
`outputs/hf-transition-20261116-01/gsm8k-archive/`. See the
[transition receipt](../results/hf_visibility_transition_01.json) and
[negative learning result](../results/qlora_real_01.json).

## History and verification

[HISTORY.md](HISTORY.md) preserves the former index verbatim, including earlier
private/unpublished labels and superseded "current" revisions. It is a dated
publication history. Current status is in this index and the catalog.

The [cleanup receipt](../results/repository_cleanup_01.json) records the local
mirror reconciliation: exactly nine small metadata files refreshed across the
three 4B packages; weights, runtimes and original manifests unchanged. All 133
published files were checked against pinned HF file identities. No remote
repository, experiment result or release dependency was changed.

The [model-card refresh receipt](../results/huggingface_card_refresh_03.json)
records the five updated 4B and 7B card revisions. Verification compared every
file at the previous and updated revisions. Only `README.md` changed in each
package.

For use/download instructions, start with the [reproduction guide](../docs/reproduce.md).
Publication tooling lives in [scripts/](../scripts/README.md); preparing a new
release requires a new reviewed payload, not reuse of this index as a manifest.
