# CaliSTIX development experiments

Working methods and results text, 9 December 2026. This is a research note for a future manuscript, not a submission-ready paper. It contains no claim of state-of-the-art performance, successful confidence calibration, or validated document-level relation extraction.

## Experimental setting

We reproduced the supplied sentence-level entity-extraction artifacts using a frozen training set of 14,103 rows and a development set of 1,385 rows containing 5,359 gold entities across 21 labels. Entity matching required equality of the sentence key, character start, character end, and type. Offsets followed zero-based, end-exclusive Unicode indexing. All gold entities remained in the denominator, including entities not represented after tokenization or truncation. The canonical evaluator was preserved byte-for-byte; its SHA256 is recorded with each evaluation.

The supplied contextual baselines consisted of three spaCy tok2vec checkpoints with seeds 1, 42, and 2026. The Transformer artifact was a RoBERTa-base softmax pilot at step 250 of 3,526 scheduled steps, using a single right-truncated sequence of up to 256 tokens. No additional optimizer steps were performed in this reproduction. spaCy processed complete sentences. Consequently, this experiment diagnoses the supplied artifacts and is not a controlled comparison between fully trained encoders under equal context budgets.

We evaluated each model separately and an exact-span union of spaCy seed 1 with the partial RoBERTa checkpoint. The union retained distinct spans and labels and recorded disagreements without assigning calibrated confidence. Majority voting remained disabled because only two model families were available. The evaluated union does not implement the full calibration and STIX-constrained reconciliation hypothesis of CaliSTIX-Doc.

## Reproduced results

| Configuration | Precision | Recall | Micro F1 | Macro F1 | TP | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|
| spaCy seed 1 | 67.55 | 60.68 | 63.93 | 39.56 | 3252 | 1562 | 2107 |
| spaCy seed 42 | 66.51 | 62.10 | 64.23 | 37.69 | 3328 | 1676 | 2031 |
| spaCy seed 2026 | 66.49 | 62.25 | 64.30 | 39.63 | 3336 | 1681 | 2023 |
| Partial RoBERTa, step 250 | 21.51 | 9.42 | 13.10 | 4.18 | 505 | 1843 | 4854 |
| Exact union, spaCy seed 1 and partial RoBERTa | 50.30 | 62.72 | 55.83 | 35.82 | 3361 | 3321 | 1998 |

Scores are percentages. Fresh CPU inference reproduced all archived spaCy prediction files byte-for-byte and matched every parsed RoBERTa prediction row. The union added 109 true positives and 1,759 false positives relative to spaCy seed 1. The recall gain was therefore insufficient to compensate for the loss of precision, with micro F1 decreasing by 8.10 percentage points. This result motivates completing and validating the Transformer branch before assessing more selective reconciliation strategies. It does not establish that calibration or constraints will recover the loss; those effects remain to be measured.

## Validity and pending evidence

The development set was used to select spaCy model-best and must not be presented as an untouched test set. Our audit found no exact or whitespace/case-normalized train/development text overlap, but original report identifiers were unavailable and near-duplicate leakage was not assessed. Sentence-level separation alone cannot establish document-level independence.

The runtime used spaCy 3.8.11 to reproduce the supplied environment although checkpoint metadata requested version 3.8.16 or later. Exact prediction parity was established on the available development rows; this observation does not prove compatibility on all possible inputs. The recorded environment also includes PyTorch 2.15.0+cpu, Transformers 4.57.3, tokenizers 0.22.1, and NumPy 2.3.5.

The supplied gold annotations do not support relation extraction evaluation. There is no independent document-level holdout, completed official E0 experiment, calibrated entity/relation confidence evaluation, or measured STIX-output quality in this intake. Those experiments must be added before a manuscript can test the central CaliSTIX-Doc hypothesis. The earlier five-tier prototype and the present Tier-2 intake should be connected only after their data, labels, model versions, and evaluation units are reconciled.
