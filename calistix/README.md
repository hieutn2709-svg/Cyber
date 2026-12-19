# CaliSTIX research

## 17 December 2026: reference snapshot and G2 checks

[Reference and review packet](reports/2026-12-17/README.md) · [Paired dev scores](reports/2026-12-17/summary/paired_scores.csv) · [Window audit](reports/2026-12-17/window_check/g2_counts.csv). Merged all three review forms by position and kept all 40 unresolved source labels. The broader AI reference changes 199 dev types. The primary result still uses original labels. The 34 external texts are grouped for provenance review only. A 9-run plan exists; G3 is not cleared, and no E0 job was launched.

## 16 December 2026: masked AI review and exact sensitivity bounds

[Read the audit](reports/2026-12-16/ai_review/README.md) · [Working paper](paper/context_coverage_results.md). Three AI readers made 1,269 first-pass decisions across 423 form entries. The reviewed alternative changes 168 of 5,359 dev types, without editing the corpus or refitting the model. Over all joint assignments of 21 types to the 287 disputed spans, the window-minus-prefix difference stays between +13.43 and +16.01 micro-F1 points for these fixed predictions. This bound does not address text leakage, annotation omissions or external validity. The original evaluation stands. No human signature, G3 clearance, E0 training or new holdout score is implied.

## 16 December 2026: evidence recovery and sensitivity analysis

The 17 November backup contained G0 receipts, G1 detail and a shared 120-mention G2 sample. [Offline replay and reviewer packet](reports/2026-12-16/README.md) supersedes the earlier inventory of missing evidence. The verified sample missed all historical failures. All 19 changed dev rows contained training passages. Removing whole flagged rows also removes practically all long inputs. We screened 34 external report texts without opening their labels or computing scores. **G3 NO_GO; E0 not started.**

## 13 December 2026: completed pilot and context comparison

The seed-1 RoBERTa pilot finished 3,526 updates on the T4. Its verified export was reused for paired inference on the same 1,385 dev rows. Micro-F1 rose from 40.78 to 55.48 with overlapping windows. The gain was concentrated on long inputs, many containing training text. This is exploratory; G3 remains NO_GO and official E0 has not run.

See the [reproduction guide and results](reports/2026-12-13/README.md), [per-label counts](reports/2026-12-13/per_label.csv) and [working paper section](paper/context_coverage_results.md). **Do not start a new training run to replay this comparison.** The 250-step checkpoint below belongs to the earlier handover.

## Historical intake: 8 December 2026

This directory versions source code from the three user-supplied inputs and records experiments executed on 8 December 2026. It is separate from the repository's older CyberEntRel and CTI Q2 experiments. Do not compare their metrics directly.

## Inputs and storage

`INPUT_MANIFEST.json` records all three uploaded files. `SOURCE_MANIFEST.json` records byte-identical source snapshots:

- `P2_DEMO_PILOT_COLAB.ipynb`: the supplied GPU training notebook, preserved unchanged.
- `vendor/pilot/`: source of `P2_DEMO_PILOT_TRAIN_KIT.zip`.
- `vendor/teacher/`, `vendor/p3/`, `vendor/unified/`: source extracted from `CALISTIX_TEACHER_HANDOVER_KIT.zip` and its nested packages.

Large checkpoints are not committed. The original 1.2 MB training ZIP, including its frozen train/dev data, is included in `inputs/` as requested. Keep the original ZIPs as the model/data artifacts; source snapshots alone are not runnable vendor distributions. In particular, vendor manifests describe the complete upstream distribution, not this source-only view. Run restoration before invoking vendor entry points. The 502 MiB handover ZIP is not uploaded as a Git blob.

## Reproduce this development audit

Use Python 3.12 and a new output directory for each run:

```bash
python calistix/scripts/restore_inputs.py --handover /path/to/01-CALISTIX_TEACHER_HANDOVER_KIT.zip --train-kit /path/to/P2_DEMO_PILOT_TRAIN_KIT.zip --output /path/to/calistix_work
python calistix/scripts/research_audit.py --workspace /path/to/calistix_work --output /path/to/saved_audit
```

The first score is a rescore of supplied predictions, explicitly marked as such. Fresh inference requires the ML dependencies:

```bash
python -m venv .venv-calistix
# Activate the venv for your operating system first.
python -m pip install -r calistix/requirements-cpu.txt
python calistix/scripts/run_fresh.py --workspace /path/to/calistix_work --output /path/to/fresh_run
```

Tests and execution evidence are under `reports/2026-12-08/`. Full predictions contain source text and are kept in the run output directory; committed metrics include input hashes and the exact denominator.

## Training instructions for a separate pilot only

For a separate, explicitly planned training run with a new output directory, open [P2_GPU_RUN_ALL.ipynb in Colab](https://colab.research.google.com/github/hieutn2709-svg/Cyber/blob/calistix-research-20261209/calistix/P2_GPU_RUN_ALL.ipynb), select T4 GPU, and Run all. The notebook downloads the hash-pinned training kit from this branch; no manual ZIP upload is needed. It requires your Drive authorization to save checkpoints. This wrapper only changes asset loading and the run output directory; the extracted training code and protocol remain byte-identical.

The unchanged original notebook is also retained:

Open `P2_DEMO_PILOT_COLAB.ipynb` in Google Colab. Select T4 GPU, choose Run all, upload the original small `P2_DEMO_PILOT_TRAIN_KIT.zip`, and mount Drive. The notebook verifies the source and trains the supplied seed-1, two-epoch, 256-token pilot. This starts a new pilot from the pinned pretrained base unless resuming a matching run created by that notebook. The partial handover has model weights, not a verified optimizer/scheduler resume state; do not treat it as a resumable 250-step training checkpoint.

Keep `STATUS.json`, `RUN_IDENTITY.json` and `P2_TRANSFORMER_NER_INTEGRATION_READY.zip` together. A successful pilot does not automatically authorize or certify official E0/production integration.

## Interpretation of the 8 December audit

- Frozen corpus: 14,103 train rows; 1,385 dev rows; all 5,359 dev entities retained in scoring.
- spaCy uses full sentences; this partial RoBERTa uses right truncation at 256 tokens. These diagnostics are not an equal-context model superiority experiment.
- Dev selected spaCy model-best, so it is not an untouched holdout.
- Sentence IDs are not original report IDs. Zero exact train/dev text overlap does not prove absence of document-level leakage or near duplicates.
- No relation-gold dataset, independent test, calibrated confidence, trained CRF, or official E0 result is supplied here. G3 remains NO_GO.
- Historical source records use three seeds 1/42/2026; retain those for baseline reproduction. Do not silently replace them with an earlier proposal's seed list.

The current spaCy runtime is 3.8.11 although checkpoint metadata requests >=3.8.16. This deliberately matches the supplied historical runtime. Fresh predictions matched all 1,385 archived rows for each seed, as recorded in `fresh_parity.json`.
