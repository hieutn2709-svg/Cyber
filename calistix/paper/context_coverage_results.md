# Context coverage and cross-split overlap in CaliSTIX entity recognition

**Working manuscript section, 13 December 2026.** This is a paired, exploratory development-set analysis of one completed pilot. It does not evaluate end-to-end STIX construction, confidence calibration, or document-level relations.

## Methods

We asked how much of the missed-entity count in a right-truncated Transformer could be recovered by changing inference alone. We kept the training data (14,103 rows, 28,912 mentions), the fixed final RoBERTa-base softmax checkpoint (seed 1, two epochs, 3,526 optimizer updates), and the independent exact-match scorer unchanged. All 5,359 gold mentions across 1,385 development rows and 21 types entered the denominator. A true positive required an exact match on source and sentence key, Unicode start and end offsets (zero-based, end-exclusive), and entity type. Micro-F1 pooled entity counts. The supplied evaluator averaged per-type F1 over supported labels for macro-F1.

The original pilot used at most 256 tokens, including two special tokens. The alternative segmented the untruncated token sequence into windows of 254 content tokens with an overlap of 128, for a hop of 126. For each token ordinal, we took the prediction from the window with the greatest minimum distance to either content boundary; ties went to the earlier window. We did not merge tokens by character offsets. We decoded the stitched BIO sequence once using the original decoder. The selector had no access to reference labels. The replay reproduced all 1,385 archived prediction lists exactly. The two variants used identical model weights; neither additional training nor threshold fitting was performed.

## Results

| Variant | Precision | Recall | Micro-F1 | Macro-F1 | TP | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|
| Single prefix | 54.99 | 32.41 | 40.78 | 26.64 | 1,737 | 1,422 | 3,622 |
| Overlapping windows | 54.24 | 56.76 | 55.48 | 32.12 | 3,042 | 2,566 | 2,317 |
| spaCy, seed 1, prior reproduction | 67.55 | 60.68 | 63.93 | 39.56 | 3,252 | 1,562 | 2,107 |
| spaCy, seed 42, prior reproduction | 66.51 | 62.10 | 64.23 | 37.69 | 3,328 | 1,676 | 2,031 |
| spaCy, seed 2026, prior reproduction | 66.49 | 62.25 | 64.30 | 39.63 | 3,336 | 1,681 | 2,023 |

Scores are percentages. The window policy recovered 1,307 of the 2,462 previously truncated gold mentions (53.09%). Two additional correct predictions appeared elsewhere and four previously correct predictions were lost. We observed 1,154 new false positives and the removal of 10 earlier false positives. Recall increased by 24.35 percentage points at a precision cost of 0.75 points. Micro-F1 rose by 14.70 points and macro-F1 by 5.48. These differences are calculated from displayed scores.

Only 20 of the 1,385 rows exceeded one window. All 20 came from APTNER and together contained 2,918 mentions (54.45% of all development mentions). Micro-F1 on these rows rose from 15.25 to 53.77. Predictions changed on 19 of them. All 1,365 shorter rows retained exactly the same predictions (micro-F1 57.39). The largest per-type gains included threat-actor (43.04 to 73.29) and location (42.50 to 70.78). This concentration limits what can be inferred about performance on typical short inputs.

The window variant still trailed spaCy seed 1 by 8.45 micro-F1 points. Relative to this reference it returned 210 fewer true positives and 1,004 more false positives. The largest remaining weaknesses among common labels included attack-pattern (31.06 vs 62.08 F1) and file (36.53 vs 58.48). These are descriptive comparisons: spaCy checkpoints were selected on development performance, whereas the Transformer checkpoint was fixed at epoch two. One Transformer seed does not support an encoder ranking.

## Validity analysis

No raw row was identical across splits. This check missed containment of shorter rows in longer ones. In a post hoc, case-sensitive scan, the complete text of 767 training rows of at least 80 Unicode characters was present inside 30 longer development rows. The reverse direction identified eight development rows inside longer training rows. At 160 characters, 359 training rows still occurred in 22 development rows. Thresholds were diagnostic, not selection criteria; all references remained in the primary evaluation.

We assigned a reference or prediction to the shared-text group only if its entire span lay within a single matched training substring of at least 80 characters in a longer development row. Among 2,203 such references, true positives rose from 213 to 1,145. Elsewhere, true positives rose from 1,524 to 1,897. Thus, 932 of the 1,305 net additional true positives (71.42%) lay in shared text. A separate screen for 20 consecutive, case-folded whitespace-delimited units yielded 825 of the net gained true positives in matching spans. Neither diagnostic identifies a causal effect of memorization or guarantees independence outside flagged regions. Raw rows may contain concatenated text from several reports. Sentence keys do not establish report provenance.

## Implications

The paired result supports a coverage effect on this particular development set. Generalization requires a separate evaluation on reports grouped by provenance and checked for cross-split overlap before model selection. The current corpus cannot support an independent report-level holdout claim. We retain the original split for historical reproduction, not as a substitute for that evaluation. The next preregistered comparison must distinguish the training window policy from the inference window policy and report seed variability. No formal E0 results, relation scores or calibrated confidence estimates are available from this pilot.
