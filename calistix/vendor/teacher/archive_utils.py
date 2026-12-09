from pathlib import Path, PurePosixPath
import hashlib, json, zipfile, stat, shutil, tempfile, urllib.request, csv, os, re
P2_NAME = 'P2_TRANSFORMER_NER_PILOT_PARTIAL_FOR_REVIEW.zip'
P3_NAME = 'P3_DECODING_ENSEMBLE_INTEGRATION_READY.zip'
P1_NAME = 'P1_SPACY_NER_INTEGRATION_PARTIAL_20261125.zip'
COMPLETE = 'CALISTIX_COMPLETE_MODEL.zip'
EXPECTED = {P2_NAME: '2e3d75c4069b4915058232564e28256e5f36bd48a4a590181fd384f4e2c60dc3',
            P3_NAME: '56928814c6136f6d8e10385a12dd656bcd9c61689c1855f65f8a71e0dd119bb5'}
WEIGHTS = 'b8503bc1632ead8101bda5821b31e834bef05389582aeba014b5bfeb5a736aed'
TOKENIZER = '4c00b5f1fbc13d7482d099571b9688d792635aab8bd79bb4e75e450a32acbd02'
LIMIT = 3 * 1024**3

def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def require(ok, message):
    if not ok: raise RuntimeError(message)

def safe_extract(path, dest):
    dest=Path(dest); dest.mkdir(parents=True,exist_ok=False)
    with zipfile.ZipFile(path) as z:
        seen=set(); total=0
        for i in z.infolist():
            p=PurePosixPath(i.filename); mode=i.external_attr >> 16
            require(not p.is_absolute() and '..' not in p.parts and '\\' not in i.filename and ':' not in i.filename and bool(p.parts), 'Unsafe ZIP path: '+i.filename)
            require(not stat.S_ISLNK(mode), 'ZIP symlink rejected')
            require(str(p) not in seen, 'Duplicate ZIP path'); seen.add(str(p))
            total+=i.file_size
            require(total<=LIMIT, 'ZIP expands beyond limit')
        require(z.testzip() is None, 'ZIP CRC failure')
        z.extractall(dest)
    return dest

def verify_original(path, expected):
    require(Path(path).is_file(), 'Missing: '+str(path))
    require(sha(path)==expected, 'SHA mismatch: '+str(path))

def locate(root, filename, predicate=lambda p:True):
    matches=[p for p in Path(root).rglob(filename) if p.is_file() and predicate(p)]
    require(len(matches)==1, f'Expected one {filename}, got {len(matches)}')
    return matches[0]