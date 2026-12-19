# CaliSTIX — RoBERTa Softmax demo pilot
Decision: P1-DEMO-PILOT-20261125-A. PILOT_RESEARCH_ONLY; G3 NO-GO, official E0 NOT RUN.

## Colab
1. Open P2_DEMO_PILOT_COLAB.ipynb. Runtime > Change runtime type > T4 GPU. Run all. Upload the small P2_DEMO_PILOT_TRAIN_KIT.zip only. No large archive or old checkpoint is required. Grant Drive access. The shared backup folder is optional; the run saves to your own MyDrive/CaliSTIX_DEMO_PILOT/P2-DEMO-ROBERTA-SOFTMAX-S1-20261125.
2. Internet downloads the pinned FacebookAI/roberta-base snapshot directly to Colab, never your PC. Suggested T4 16GB GPU, 12GB+ system RAM, 8GB+ free Drive (two intermediate checkpoints during save, final model and ZIP), 8GB+ local disk. Actual usage logged; no runtime guarantee. FP32 batch 8; if OOM stop and report, do not silently alter approved configuration.
3. Checkpoint every 250 batches and at end; latest completed verified checkpoint kept, previous removed only after new verified checkpoint and pointer exist. Do not run simultaneous copies. Resume same notebook with RESUME=True; source/config/run identity must match. GPU/runtime version differences can affect numerical reproducibility. Only resume checkpoint created by your own run. Never load unknown pickle.
4. STATUS.json records actual results or errors. Final P2_TRANSFORMER_NER_INTEGRATION_READY.zip is generated only after completed training, Dev evaluation (full 5359 Gold), actual example predictions, GPU and CPU reload, schema and manifest checks. Final ZIP is saved directly to Drive. Share the file (read access) with team and send STATUS.json. Download to personal backup later; this remains PENDING until actually performed.

## Inference after extracting final ZIP
In Colab terminal or notebook:
`pip install -r requirements.txt` (use installed compatible PyTorch; exact training environment recorded separately).
`python transformer_ner.py --text "APT28 deployed a backdoor." --doc-id CTI-01 --device cpu`
Or `from transformer_ner import predict, emission_logits`. Both take `(text, doc_id)`; no Gold needed. Raw offsets zero-based end-exclusive, Unicode code points. `confidence=null`, `confidence_status=UNCALIBRATED`. Preserve model_id. Do not feed null into production calibration. Person 3 can use `emission_logits` for research fusion (raw offsets, masks, 43 BIO logits). Deduplicate exact spans across models by `(doc_id,start,end,label)` while retaining contributors; preserve conflicts for review, no auto numeric fusion. No production adapter.

## Method
New independent pilot, not recovered historical checkpoint. Seed 1, epoch 2, max length 256 incl special tokens, LR 2e-5, unweighted CE ignore_index=-100, FP32 AdamW, batch 8, weight_decay .01, linear warmup .1, grad clip 1.0; final epoch 2 fixed, no checkpoint selection using testcase. Right truncation only; no sliding window or CRF. Supervision masks tokens touched by nonrepresentable/truncated Gold. Report all Gold and coverage reasons; never exclude Dev Gold in evaluator. Existing RoBERTa decoder/offset module copied byte-for-byte from ancestor A, not official G2 approval. Results cannot prove superiority over spaCy. CPU local tests are synthetic, not proof of GPU execution. New training, no model weights in train kit.
