# CaliSTIX intake and experiment execution plan

Goal: version the three supplied inputs as a reproducible research package and execute available experiments without presenting pilot or development results as independent paper evidence.

Architecture: keep supplied components byte-identical under vendor snapshots; restore datasets and model assets from original archives outside Git; use the canonical evaluator and P3 fusion. All additions are confined to calistix/ on a dedicated branch.

Scope: intake, integrity verification, CPU tests and inference, development evaluation, GPU-ready pilot notebook, evidence report. Existing official E0, G3, CRF and production statuses are preserved. No new modeling protocol is silently substituted.

- [x] Record the SHA256 and sizes of all three inputs and embedded archives; verify frozen datasets and model manifests.
- [x] Import source code and notebooks; retain large checkpoints in the supplied archive and document restoration.
- [x] Test strict matching of document IDs, raw text, labels and gold spans before scoring saved predictions or union.
- [x] Execute canonical rescore, saved-prediction union, train/dev overlap audit and fresh CPU inference if dependencies load.
- [x] Run original software tests; record observed environment and failures without changing frozen source.
- [x] Publish branch and draft PR; verify remote content. Provide GPU notebook and distinguish executed work from pending training/independent test.

Review focus: missing prediction rows must fail; differing gold/text must fail; partial RoBERTa must remain marked partial; sentence keys are not native document IDs; a public source snapshot must not accidentally include credentials or oversized model binaries.

Execution record: 75 original tests and 11 additional tests passed. Fresh inference reproduced all supplied predictions. The independent review identified checkpoint identity and seed-provenance weaknesses; these were corrected with failing-then-passing tests. The partial-only runner option was removed to make completion receipts unambiguous. GPU training preflight failed because CUDA is unavailable; this is documented as pending work, not a successful training run. Publication uses the connected GitHub API because local git push has no credentials.
