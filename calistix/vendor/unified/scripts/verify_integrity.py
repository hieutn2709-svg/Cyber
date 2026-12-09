"""Verify SHA-256 source manifest without modifying any source file."""
from pathlib import Path
import csv,hashlib,sys
root=Path(__file__).resolve().parents[1]
path=root/'SHA256SUMS.csv'
with path.open(encoding='utf-8',newline='') as fh:
    rows=list(csv.DictReader(fh))
errs=[]
for item in rows:
    f=root/item['path']
    if not f.is_file(): errs.append(f'MISSING: {item["path"]}');continue
    h=hashlib.sha256(f.read_bytes()).hexdigest()
    if h!=item['sha256']: errs.append(f'MISMATCH: {item["path"]}')
print(f'Manifest checked: {len(rows)} files, errors: {len(errs)}')
if errs: print('\n'.join(errs));sys.exit(2)
