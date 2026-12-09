# Provenance (bundled project inputs)

Source ZIP: `CTI_Pentad_Person3_Release_v5_2026-11-17.zip` provided in this conversation, including Person-1 spaCy handover and Person-2 Transformer reference source. Gold datasets, original evaluator, 3 checkpoint folders and Run B prediction JSONL were extracted read-only. The new integration only copies these files; does not modify production.

Additional `P3_G2R_INDEPENDENT_REVIEW_18-11-2026.zip` provides G2R evidence extraction and independent memo; the original P2 full release is not included in that ZIP.

The new `models/spacy/seed_*/model-best` folders are file copies of the Person-1 checkpoint directories. `vendor/person2_reference/` contains source files copied unchanged from the historical Person-2 code tree, not trained model weights. The SHA-256 manifest records every shipped file.

`evidence/person3/predictions_*` are a single Run B synthetic50 snapshot; those are not new G3 outputs. `evidence/person3/g2r_20261118/` holds independent review data, NOT raw full P2 post-patch release.
