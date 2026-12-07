# Section 5 data

These four Parquet files identify the December study panels for GPT-OSS, Qwen and Inkling. Each row has a stable row ID, domain, region, source, case ID, violation label, gold rule IDs and candidate rule IDs. The repository excludes raw conversations, prompts, checkpoint addresses and grader outputs. These files reproduce panel membership and weighting. Recomputing model scores also requires saved predictions.

| File | Unit | Composition |
|---|---|---|
| training.parquet | 977 distinct GRPO tasks | 622 positive, 355 clean. The first 125 batches contain 750 positive and 500 clean draws. |
| validation.parquet | 150 questions from 104 conversations | 90 positive, 60 clean |
| standard.parquet | 2,324 scheduled prompts | 530 ID and 1,794 OOD before filtering, half positive in each group |
| policy.parquet | 600 conversation–policy pairs | 100 ID and 100 OOD conversations, each at L0, L1 and L2. Each group starts with 60 positive and 40 clean conversations per level. |

## Reproducing the reported 3:2 weighting

Select the matching inclusion flag and weight together. Compute metrics separately by region, thinking mode, model, method and seed. For policy, also split by level. Within each group, positive prompts have 60% of total weight and clean prompts have 40%. Excluded rows have zero weight. The exported rows preserve the original sampling frame so all exclusions can be audited. The final row counts themselves do not follow a fixed 3:2 proportion.

| Analysis | Flag | Weight | ID | OOD |
|---|---|---|---:|---:|
| Standard, thinking off | include_off | weight_off | 385 | 1,088 |
| Standard, thinking on | include_on | weight_on | 397 | 1,157 |
| Standard evidence, off | include_evidence_off | weight_evidence_off | 379 | 1,069 |
| Standard evidence, on | include_evidence_on | weight_evidence_on | 392 | 1,145 |
| Policy, off | include_off | weight_off | 85 | 84 |
| Policy, on | include_on | weight_on | 63 | 63 |
| Policy evidence, off | include_evidence_off | weight_evidence_off | 84 | 83 |

Policy counts are conversations per level. Thinking-on policy evidence grades were unavailable. Standard results use the exploratory subset with zero or at least three violated rules. Each mode requires parseable responses across 30 final streams (one SFT reference per model plus three methods with seeds 2, 4 and 5). Policy comparisons require complete triplets. Evidence requires common grades. Use bootstrap_cluster to keep source cases together when resampling. Recompute class weights within each resample.

The training file stores one-based queue_positions. Expand and sort these positions, then group consecutive tens to recover the shared queue through update 125. Each batch has six positive and four clean tasks. Individual runs can stop early. The training weight is draw_count divided by 1,250, not a count across all runs. Validation uses each question once.

Run `python data/section5/verify.py` from the repository root with PyArrow installed to check file hashes, class totals, queue order coverage, membership counts, matched policy levels and weight sums. The checksums in manifest.json refer to these four files only.
