"""Fresh CPU inference from supplied checkpoints, then canonical development scoring."""
import argparse,json,os,subprocess,sys,time
from pathlib import Path

def main():
 p=argparse.ArgumentParser();p.add_argument('--workspace',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 w=a.workspace.resolve();out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
 env=dict(os.environ,OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
 u=next((w/'unified').iterdir());started=time.perf_counter()
 for seed in (1,42,2026):
  print('FRESH SPACY',seed,flush=True)
  subprocess.run([sys.executable,'-m','tier2_unified','predict','--backend','spacy','--seed',str(seed),'--input','data/dev.jsonl','--output',str(out/f'spacy_seed{seed}.jsonl')],cwd=u,env=env,check=True)
 print('FRESH ROBERTA PARTIAL 250 STEPS',flush=True)
 code='''import sys,json,time,torch
from pathlib import Path
torch.set_num_threads(2)
sys.path.insert(0,sys.argv[1])
from common import read_rows,verify_manifest,ROOT
from transformer_ner import Predictor
verify_manifest(ROOT)
p=Predictor(device="cpu");start=time.perf_counter()
with Path(sys.argv[2]).open("x") as f:
 for i,r in enumerate(read_rows("dev"),1):
  es=p.predict(r["text"],r["doc_id"])
  f.write(json.dumps({"doc_id":r["doc_id"],"entities":r["entities"],"predictions":[[e["start"],e["end"],e["label"]] for e in es]})+"\\n")
  if i%100==0:print("ROBERTA",i,"/1385",round(time.perf_counter()-start,1),"seconds",flush=True)
print("P2 COMPLETE",time.perf_counter()-start,flush=True)
'''
 subprocess.run([sys.executable,'-u','-c',code,str(w/'p2_partial'),str(out/'roberta_partial_step250.jsonl')],env=env,check=True)
 import importlib.metadata as im,platform
 receipt={'status':'FRESH_CPU_INFERENCE_COMPLETE','completed_configurations':['spacy_seed1','spacy_seed42','spacy_seed2026','roberta_partial_step250'],'scoring_status':'PENDING','training_added':False,'seconds':time.perf_counter()-started,'python':sys.version,'platform':platform.platform(),'dependencies':{x:im.version(x) for x in ['torch','spacy','transformers','tokenizers','numpy','safetensors']},'torch_threads':2,'gpu':False,'P2_training_step':250,'P2_target_steps':3526,'G3':'NO_GO','official_E0':'NOT_RUN'}
 (out/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
 subprocess.run([sys.executable,str(Path(__file__).with_name('research_audit.py')),'--workspace',str(w),'--fresh',str(out),'--output',str(out/'evaluation')],check=True)
 receipt['scoring_status']='COMPLETE';(out/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
if __name__=='__main__':main()
