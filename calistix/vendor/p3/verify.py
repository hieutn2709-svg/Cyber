"""Verify all distributed manifest bytes; ignores later output/pytest caches."""
import csv,hashlib,json
from pathlib import Path
root=Path(__file__).resolve().parent
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
with (root/'SHA256SUMS.csv').open(encoding='utf-8',newline='') as f:rows=list(csv.DictReader(f))
assert len(rows)==len({r['path'] for r in rows}),'duplicate manifest path'
for r in rows:
 p=root/r['path'];assert p.is_file() and p.stat().st_size==int(r['bytes']) and sha(p)==r['sha256'],r['path']
prov=json.loads((root/'configs/SOURCE_PROVENANCE.json').read_text(encoding='utf-8'))
for p,m in prov['decoder_files'].items():assert sha(root/p)==m['packaged_sha256'],p
for p,h in prov['spacy_files'].items():assert sha(root/'models/spacy_seed1'/p)==h,p
assert sha(root/'p3_integration/vendor/tier2_eval_independent.py')=='b7d164107b2f997772dcdf236a4a7d8182244b5842bfe1a234a062a7cee1a4a6'
print(f'{len(rows)}/{len(rows)} manifest files VERIFIED; source/evaluator/checkpoint hashes match packaged provenance')
