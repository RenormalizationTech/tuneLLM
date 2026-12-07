# Results and research records

These files record completed runs and decisions. Start with the
[results overview](../README.md#results-at-a-glance) and
[saved examples](../docs/showcase.md), then follow the relevant source record.

| Location | Contents |
| --- | --- |
| Root JSON reports | Compact experimental outcomes, asset checks and publication/maintenance receipts |
| `protocols/` | Registered study bindings, source hashes and phase locks |
| `reviews/` | Scientific/design/code reviews and associated verification records |
| `diagnostics/` | Bounded follow-up analyses; distinct from confirmatory outcomes |
| `model_assets/` | Pinned upstream model-file metadata |
| `refusal_source_licenses/` | Retained source/license evidence |

The [final Qwen3.8 project closeout](qwen38_project_closeout_02.json) binds all five
public 27B packages, the unchanged study outcomes and public GPU verification.

Useful starting records: [benchmark summary](benchmark_summary.json),
[physics QLoRA](physics_prl_final.json), [7B refusal transfer](refusal_7b_transfer_01.json),
[selected benign diagnostic](refusal_7b_benign_transfer_01.json),
[7B joint traits](steering_publication_joint_04.json) and
[27B NF4 smoke](qwen38_27b_nf4_execution_01.json). The completed
[27B closeout report](qwen38_science_summary_01.json) links the quantization screen,
QASPER positive fixed-subset result, PRL experimental negative result and all four
verified Hugging Face releases. Original run receipts retain their capture-time
status; final combined reports and the release catalog describe the closeout.

The separate [27B sarcasm closeout](qwen38_sarcasm_01.json) records a
development null, with no final run or retained controller. The
[execution guide](../docs/qwen38_sarcasm_execution.md) links the original
registration, reporting addendum and independent reviews. The
[timing summary](qwen38_timing_summary_01.json) separates earlier quantization
builds, comparisons and adapter training/evaluation.

The separately registered [activation/stronger-GCAD follow-up](qwen38_sarcasm_followup_01.json)
records strong sarcasm at strengths 8/16, with coherence failures that leave no
qualifying candidate. Its [execution guide](../docs/qwen38_sarcasm_followup_execution.md)
links the figure, activation analysis and independent verification.

Older receipts may say private, unpublished or awaiting deployment. They describe
that receipt's time; [the current release index](../releases/README.md) and
[current roadmap](../docs/project_tracks.md) describe present status. Do not edit
old results to update those labels. Add a new dated receipt for a later action.
The [4B and 7B model-card refresh](huggingface_card_refresh_03.json) records the
new card revisions and verifies that non-card files match the earlier releases.
Raw generations, judge journals, checkpoints and detailed local verification
reports are retained under ignored `outputs/` and `artifacts/`.


The [27B sarcasm controls publication](qwen38_sarcasm_huggingface_publication_01.json)
and [public verification](qwen38_sarcasm_public_verification_01.json) record the
experimental tunable release. The latter binds an anonymous controls snapshot,
re-hashed base files from the earlier pinned cache, and exact local/public GPU
mechanics. The pre-load cache-layout failure remains preserved; the subsequent
wrapper fix changed no steering arithmetic or scientific outcome.
