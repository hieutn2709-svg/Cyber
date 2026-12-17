# Context coverage and cross-split overlap in CaliSTIX entity recognition

**Working manuscript section, updated 17 December 2026.** This is a paired, exploratory development-set analysis of one completed pilot. It does not evaluate end-to-end STIX construction, confidence calibration, or document-level relations.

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

## Sensitivity to overlap and annotation differences

We rescored the two saved prediction sets without fitting the model or changing any annotations. Each exclusion rule was applied to both policies. We distinguish removal of complete rows from exclusion of individual mentions and predictions fully contained within one exact match. The latter retains the complete text seen by the model; this is a scoring restriction, not a new inference experiment. The overlap thresholds were chosen after the pilot. [All sensitivity tables](../reports/2026-12-16/sensitivity.csv) include the denominators and error counts.

| Scoring population | Gold | Prefix micro-F1 | Window micro-F1 | Difference (pp) |
|---|---:|---:|---:|---:|
| Full development set | 5,359 | 40.78 | 55.48 | +14.70 |
| Drop rows containing a full training row of at least 80 characters | 2,357 | 57.47 | 57.47 | 0.00 |
| Drop rows at 160 characters | 2,483 | 57.09 | 57.87 | +0.78 |
| Exclude only spans contained in matches at 80 characters | 3,156 | 51.30 | 57.56 | +6.26 |
| Exclude only spans contained in matches at 160 characters | 4,129 | 45.93 | 55.97 | +10.04 |

All 19 rows with changed predictions were among the 30 containing a training passage at the 80-character threshold. Removing these 30 rows retained only one of the 20 long rows. Its five mentions were already inside the first window. The zero difference therefore provides no estimate of the benefit on previously unseen long documents. Conversely, leaving out just one long row at a time yielded improvements ranging from 12.29 to 14.85 points: the result cannot be traced to one extreme row alone. This range measures influence, not sampling uncertainty.

We also compared annotation consistency by translating training offsets to their location inside the matched development text and taking the union of projected typed spans. We counted each development mention once, prioritizing an exact typed match, then an exact boundary match with a different type, then any partial overlap. Of 2,203 enclosed development mentions, 1,717 had an identical annotation in the training text, 287 had the same boundaries but a different type, 34 had only partial overlap and 165 had no overlapping annotation. Of the 287 disagreements, 221 paired a training *tool* label with a development *malware* label, and 61 paired training *malware* with development *file*. These comparisons identify possible differences in annotation policy. They do not establish which label is correct.

## How much can the 287 type disputes explain?

We separated disagreement over entity type from disagreement over whether a span should exist. The 287 conflicting development mentions occurred in just 18 rows. We presented each marked span, up to 132 characters of context on each side, and the 21 admissible types to three separate AI readers from the same model family. We withheld corpus labels and model predictions. Readers could abstain. On this subset, pairwise agreement on the initial response, treating abstention as a category, ranged from 93.03% to 95.82%. Correlated model errors, repeated terms and selection of disputed spans preclude interpreting these percentages as human agreement or accuracy.

We retained 250 unanimous type proposals with at least medium self-rated confidence from each reader. For the remainder, we required two such votes for a type and confirmation on rereading by the third reader (C), who then saw the initial votes. This rereading was not a fourth vote. Seventeen further proposals met the rule. Of 267 retained types, 99 matched the development label, 99 the training label, and 69 neither. We preserved 20 unresolved development labels. The two additional context reviews of unresolved cases were diagnostic only. We did not use any of the other review panels to change the reference.

| Reference convention | Types changed | Prefix micro-F1 | Window micro-F1 | Difference (pp) |
|---|---:|---:|---:|---:|
| Original development labels | 0 | 40.78 | 55.48 | +14.70 |
| Unanimous proposals only | 154 | 40.90 | 56.11 | +15.21 |
| Proposals after rereading | 168 | 40.90 | 56.10 | +15.20 |
| Training type at every disputed span | 287 | 40.60 | 55.07 | +14.47 |

These [post hoc perturbations](../reports/2026-12-16/ai_review/scores.csv) change the scoring reference only. The reviewed alternative added five prefix and 34 window true positives without changing a single prediction. We retained the original scores for model reporting.

We also computed an exact bound that requires no trust in the AI labels. The number of reference spans and predictions is fixed. Consequently, each policy's micro-F1 in percentage points is 200 times its true positive count divided by the sum of the reference and prediction counts. At a disputed span with proposed type t, its contribution to the paired difference is 200 times the window match indicator divided by 10,967, minus 200 times the prefix match indicator divided by 8,518. Both indicators use the **same** type t. With unique boundaries within each row and independent type choices, the smallest and largest joint differences are the sums of the respective per-span extrema plus the fixed contribution of all remaining spans.

Restricting each choice to the two source labels gave a range of **+13.45 to +15.72 points**. Allowing any of the 21 types gave **+13.43 to +16.01 points**; only 154 of the 287 positions could affect the difference. We reconstructed the four endpoint assignments and checked them with the original scorer. These are deterministic limits on a specific source of error, not confidence intervals. They do not cover missing entities, boundary changes, retraining, or cross-split leakage. The improvement on this split cannot be explained solely by the 287 type disputes.

## Extending the sensitivity check beyond disputed mentions

We then asked whether the result depended on restricting the audit to the 287 type conflicts. For this separate analysis we combined the conflict panel, a stratified sample of 120 development mentions and 16 historical alignment failures. These panels contain 423 entries but only 418 distinct positions after matching split, row and offsets. All five repeated positions received consistent decisions. Of 378 distinct AI proposals, 178 repeated the source type, 199 differed on development data, and one differed on a training example. We preserved the original type at 40 unresolved positions. We recorded the training discrepancy for review only.

Relative to the conflict-only analysis, the broader reference changed 31 additional development types. Across the 199 positions, 56 previously incorrect window predictions became correct and 21 previously correct predictions became incorrect. The corresponding prefix counts were nine and five. These shifts yielded [micro-F1 scores](../reports/2026-12-17/summary/paired_scores.csv) of 40.88 for the prefix and 56.11 for sliding windows, a difference of 15.23 points. The extra 31 changes accounted for just one net window match and one net prefix loss. The broader reference therefore carried little additional weight in the paired comparison, despite changes in individual label counts.

The small aggregate shift concealed a larger change for *malware*. Under sliding windows, [type-specific F1](../reports/2026-12-17/summary/per_label.csv) rose from 48.97 to 52.95 as reference support fell from 736 to 657 and true positives rose from 380 to 390. This contrast reflects both reclassification and a changed denominator. The conditional bounds above apply only to the original 287 positions. Neither reference variant supplied new training supervision or independent evidence of accuracy.

## Reproducibility and future evaluation

Replaying the archived tokenizers reproduced 37,513 mention–configuration observations (5,359 mentions across seven configurations). At a length of 512, a single prefix covered 3,280, 3,232 and 3,266 references for RoBERTa, BERT and SecureBERT, respectively. Overlapping windows yielded exact boundaries for 5,359, 5,356 and 5,359 references. Neither coverage nor BIO reconstruction measures prediction quality. The same stratified 120 development mentions passed for all three tokenizers, but none of the historical failures occurred in this sample. Full-corpus checks are therefore necessary.

We identified 34 candidate reports in the plain-text test directory of [AnnoCTR (Lange et al., 2024)](https://aclanthology.org/2024.lrec-main.103/). The [pinned inventory](../reports/2026-12-16/external_inputs.json) covers this directory alone. Each report exceeded 510 content tokens. We found no exact 80-character substring or ten consecutive normalized alphanumeric tokens in common with an individual CaliSTIX training or development row. Fourteen within-corpus pairs shared ten-token sequences. These reports remain candidates pending provenance review, annotation harmonization and a fixed evaluation protocol. We did not open the test labels or score this collection.

All three BERT development boundary failures occurred in passages containing the corresponding training rows. On 64 [constructed controls](../reports/2026-12-16/ai_review/controls/controls.json), the proposed offset extension exactly recovered all 64 targets when an invisible character was defined to belong to the span. On the identical strings with visible-only boundaries it recovered none; native offsets showed the reverse. These paired fixtures test annotation conventions, not their prevalence. None of the 34 candidate reports contained either target character, so that collection cannot resolve the convention.

Two AI reviews proposed three common report links. Two of these pairs shared no normalized ten-token sequence. We provisionally grouped the 34 reports into 28 blocks by taking the union of both readers' links, with seven reports in disputed blocks. The result illustrates why a string-overlap screen alone cannot establish event independence. No external predictions or labels were used.

For a separate check at length 512 and overlap 128, we decoded the assigned reference BIO tags for each window and compared the resulting multiset of spans across windows with the original 34,271 annotations. This [multiplicity audit](../reports/2026-12-17/window_check/g2_counts.csv) found no additional or duplicate spans for any candidate. Native BERT offsets failed to represent ten training and three development mentions. Projecting the affected boundaries restored the 13 mentions and changed 44 token positions from ignored to supervised. For SecureBERT, masking 39 whitespace positions removed 38 outside tags and one entity-continuation tag without changing the reconstructed spans. Identical decoded annotations can therefore conceal different supervision during fitting. These checks do not test predicted logits.

## Implications

The paired result supports a coverage effect on this particular development set. Generalization requires a separate evaluation on reports grouped by provenance and checked for cross-split overlap before model selection. The current corpus cannot support an independent report-level holdout claim. We retain the original split for historical reproduction, not as a substitute for that evaluation. The next preregistered comparison must distinguish the training window policy from the inference window policy and report seed variability. No formal E0 results, relation scores or calibrated confidence estimates are available from this pilot.
