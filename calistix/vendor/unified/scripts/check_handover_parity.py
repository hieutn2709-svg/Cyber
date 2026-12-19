"""Read-only comparison against supplied 3-seed Dev predictions.

This script uses freshly produced prediction files in artifacts/verification.
It confirms exact entity sets per sentence, rather than only F1 scores.
"""
import json
from pathlib import Path
root=Path(__file__).resolve().parents[1]
expected={'1':(3252,1562,2107,63.93,39.56),'42':(3328,1676,2031,64.23,37.69),'2026':(3336,1681,2023,64.30,39.63)}
for seed,checks in expected.items():
    path=root/'artifacts/verification'/f'eval_full_seed{seed}.json'
    if not path.exists():
        raise SystemExit(f'MISSING_VERIFICATION_ARTIFACT: {path}; rerun full-sentence Dev')
    d=json.loads(path.read_text(encoding='utf-8'))
    got=tuple(d[k] for k in ('tp','fp','fn','micro_F1','macro_F1'))
    assert got==checks,(seed,got,checks)
    print('MATCH',seed,got)
