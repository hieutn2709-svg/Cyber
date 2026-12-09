"""Tạo ZIP bàn giao sau khi kiểm SHA hai nguồn gốc; không chứng nhận inference."""
from pathlib import Path
from archive_utils import EXPECTED, P1_NAME, sha, verify_original
import zipfile, json
ROOT=Path(__file__).resolve().parent
out=ROOT.parent/'CALISTIX_TEACHER_FULL.zip'
for name,h in EXPECTED.items():
    verify_original(ROOT/'originals'/name,h)
files=['README_VI.md','HUONG_DAN_DOC_CODE.md','archive_utils.py','document_io.py','run_demo.py','requirements.txt','make_handover.py','BAO_CAO_TONG_HOP_SAN_PHAM_CALISTIX.docx','CALISTIX_RUN_DEMO.ipynb']
manifest={'scope':'RESEARCH_DEMO_ONLY','G3':'NO_GO','original_sha256':EXPECTED,'inference_test':'NOT_CERTIFIED_BY_PACKAGER','CRF':'NOT_AVAILABLE'}
p1=ROOT/'originals'/P1_NAME
if p1.exists(): manifest['p1_supplementary_sha256']=sha(p1)
with zipfile.ZipFile(out,'x',compression=zipfile.ZIP_STORED,allowZip64=True) as z:
    for name in files: z.write(ROOT/name,'CALISTIX_TEACHER/'+name)
    for name in EXPECTED: z.write(ROOT/'originals'/name,'CALISTIX_TEACHER/originals/'+name)
    if p1.exists(): z.write(p1,'CALISTIX_TEACHER/originals/'+P1_NAME)
    z.writestr('CALISTIX_TEACHER/HANDOVER_STATUS.json',json.dumps(manifest,indent=2))
with zipfile.ZipFile(out) as z:
    if z.testzip() is not None: raise RuntimeError('CRC failure')
print(out, out.stat().st_size, sha(out))
