"""Restore verified original inputs outside Git. No model files are downloaded."""
import argparse,json,sys,shutil,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'vendor/teacher'))
from archive_utils import safe_extract,sha,verify_original,EXPECTED,P2_NAME,P3_NAME

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--handover',type=Path,required=True);p.add_argument('--train-kit',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 manifest=json.loads((ROOT/'INPUT_MANIFEST.json').read_text())
 hashes={r['filename']:r['sha256'] for r in manifest}
 verify_original(a.handover,hashes['01-CALISTIX_TEACHER_HANDOVER_KIT.zip'])
 verify_original(a.train_kit,hashes['P2_DEMO_PILOT_TRAIN_KIT.zip'])
 a.output.mkdir(parents=True,exist_ok=False)
 safe_extract(a.train_kit,a.output/'pilot');safe_extract(a.handover,a.output/'handover')
 teacher=a.output/'handover/CALISTIX_TEACHER'; originals=teacher/'originals'
 found={sha(p):p for p in originals.glob('*.zip')}
 for name,subdir in [(P2_NAME,'p2_partial'),(P3_NAME,'p3')]:
  if EXPECTED[name] not in found:raise RuntimeError('Missing verified archive: '+name)
  path=found[EXPECTED[name]];safe_extract(path,a.output/subdir)
  # Uploaded P3 name contains an encoded download suffix; preserve bytes and restore the canonical alias.
  if path.name!=name:shutil.copy2(path,originals/name)
 unified=originals/'CTI_Pentad_Tier2_Unified_Research_v1_20261118.zip'
 verify_original(unified,'980d198800f76e61a264ee54ea8ac379abad8e4e339431ac05d66a23d05c337f')
 safe_extract(unified,a.output/'unified')
 subprocess_code='from common import *;verify_manifest(ROOT);verify_frozen();print("PILOT VERIFIED")'
 import subprocess
 subprocess.run([sys.executable,'-c',subprocess_code],cwd=a.output/'pilot',check=True)
 subprocess.run([sys.executable,'verify.py'],cwd=a.output/'p3',check=True)
 print('RESTORED:',a.output.resolve())
if __name__=='__main__':main()
