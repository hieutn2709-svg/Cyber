"""Reproducible development-data audit; never labels these scores as holdout results."""
import argparse, csv, hashlib, importlib.util, json, sys
from collections import Counter
from pathlib import Path

def read(p):
 return [json.loads(s) for s in Path(p).read_text(encoding='utf-8').splitlines() if s.strip()]
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def checkpoint_identity(directory):
 files=sorted(p for p in Path(directory).rglob('*') if p.is_file() and '__pycache__' not in p.parts)
 if not files:raise ValueError('missing checkpoint files')
 records=[(p.relative_to(directory).as_posix(),sha(p)) for p in files]
 return hashlib.sha256(json.dumps(records,separators=(',',':')).encode()).hexdigest()
def validate_spacy_run(rows,seed,checkpoint_sha,dev_sha):
 expected={'seed':seed,'checkpoint_tok2vec_sha256':checkpoint_sha,'source_file_sha256':dev_sha,'window_unit':'full_sentence'}
 for row in rows:
  if any(row.get('run',{}).get(k)!=v for k,v in expected.items()):raise ValueError('spaCy run provenance mismatch')
def key(r):return f"{r['source']}:{r['sent_id']}"
def checked_predictions(gold, predictions):
 gs={key(r):r for r in gold}
 if len(gs)!=len(gold):raise ValueError('duplicate gold keys')
 ps={}
 for r in predictions:
  k=r.get('doc_id',r.get('sentence_key'))
  if k in ps:raise ValueError('duplicate prediction keys')
  ps[k]=r
 if set(gs)!=set(ps):raise ValueError('prediction keys do not equal gold keys')
 result={}
 for k,g in gs.items():
  r=ps[k]; text=g['text']
  if 'text' in r and r['text']!=text:raise ValueError('raw text mismatch')
  if 'entities' in r and {tuple(e) for e in r['entities']}!={tuple(e) for e in g['entities']}:raise ValueError('gold mismatch')
  spans=[]
  for e in r['predictions']:
   s,t,l=(e['start'],e['end'],e['label']) if isinstance(e,dict) else e
   if type(s)!=int or type(t)!=int or not 0<=s<t<=len(text) or not isinstance(l,str):raise ValueError('invalid span')
   if isinstance(e,dict) and 'text' in e and e['text']!=text[s:t]:raise ValueError('substring mismatch')
   spans.append((s,t,l))
  result[k]=spans
 return result

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--workspace',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--fresh',type=Path);a=p.parse_args()
 if a.output.exists():raise FileExistsError('Use a new output directory')
 w=a.workspace.resolve();u=next((w/'unified').iterdir());p2=w/'p2_partial';p3=w/'p3'
 sys.path[:0]=[str(w/'pilot'),str(p3)]
 from evaluator.tier2_eval_independent import score
 from p3_integration.fusion import fuse_predictions,model_output
 frozen=json.loads((w/'pilot/pilot_config.json').read_text())['frozen']
 for name,h in frozen.items():
  if sha(w/'pilot'/name)!=h:raise ValueError('frozen hash mismatch '+name)
 if sha(p2/'data/dev.jsonl')!=sha(w/'pilot/data/dev.jsonl') or sha(u/'data/dev.jsonl')!=sha(w/'pilot/data/dev.jsonl'):raise ValueError('different dev datasets')
 gold=read(w/'pilot/data/dev.jsonl');train=read(w/'pilot/data/train.jsonl');labels=set(json.loads((w/'pilot/configs/labels.json').read_text()))
 files={f'spacy_seed{s}':(a.fresh/f'spacy_seed{s}.jsonl' if a.fresh else u/f'artifacts/verification/dev_spacy_full_seed{s}.jsonl') for s in (1,42,2026)}
 files['roberta_partial_step250']=a.fresh/'roberta_partial_step250.jsonl' if a.fresh else p2/'DEV_PREDICTIONS.jsonl'
 raw={name:read(path) for name,path in files.items()}
 for seed in (1,42,2026):validate_spacy_run(raw[f'spacy_seed{seed}'],seed,sha(u/f'models/spacy/seed_{seed}/model-best/tok2vec/model'),sha(w/'pilot/data/dev.jsonl'))
 pred={name:checked_predictions(gold,rows) for name,rows in raw.items()}
 file_hashes={name:sha(path) for name,path in files.items()}
 checkpoint_hashes={f'spacy_seed{s}':checkpoint_identity(u/f'models/spacy/seed_{s}/model-best') for s in (1,42,2026)}
 checkpoint_hashes['roberta_partial_step250']=sha(p2/'model/model.safetensors')
 if any(e[2] not in labels for rows in pred.values() for spans in rows.values() for e in spans):raise ValueError('unknown prediction label')
 metrics={name:score((key(g),g['entities'],rows[key(g)]) for g in gold) for name,rows in pred.items()}
 unions={};conflicts=Counter();majority=Counter()
 for g in gold:
  k=key(g); env=[]
  for mid,name,fam in [('person1_spacy','spacy_seed1','spacy_tok2vec'),('person2_transformer','roberta_partial_step250','transformer:roberta')]:
   entities=[dict(start=s,end=e,label=l,text=g['text'][s:e]) for s,e,l in pred[name][k]]
   env.append(model_output(k,g['text'],mid,entities,model_family=fam,checkpoint_id=checkpoint_hashes[name],origin='SAVED_PREDICTIONS',provenance={'encoder':'roberta' if mid=='person2_transformer' else 'spacy','source_predictions_sha256':file_hashes[name],'generation':'fresh_inference' if a.fresh else 'supplied_predictions'}))
  fused=fuse_predictions(env,g['text'],doc_id=k,method='union')
  if fused['status']!='OK_RESEARCH_ONLY':raise RuntimeError('union blocked')
  unions[k]=[(e['start'],e['end'],e['label']) for e in fused['entities']]
  conflicts.update(x['kind'] for x in fused['conflicts'])
  majority[fuse_predictions(env,g['text'],doc_id=k,method='majority')['status']]+=1
 metrics['union_spacy1_roberta_partial']=score((key(g),g['entities'],unions[key(g)]) for g in gold)
 train_texts={r['text'] for r in train};train_norm={' '.join(r['text'].split()).casefold() for r in train}
 overlap={'train_rows':len(train),'dev_rows':len(gold),'dev_gold':sum(len(g['entities']) for g in gold),'dev_exact_text_in_train':sum(g['text'] in train_texts for g in gold),'dev_case_whitespace_normalized_in_train':sum(' '.join(g['text'].split()).casefold() in train_norm for g in gold),'dev_internal_duplicate_text_rows':len(gold)-len({g['text'] for g in gold}),'original_document_ids_available':False,'near_duplicate_audit':'NOT_RUN'}
 a.output.mkdir(parents=True)
 payload={'status':'DEVELOPMENT_DIAGNOSTIC_ONLY','mode':'fresh_inference_then_rescore' if a.fresh else 'rescore_supplied_predictions','training_added':False,'official_E0':'NOT_RUN','G3':'NO_GO','relation_evaluation':'NO_RELATION_GOLD','denominator_policy':'all 5359 gold entities; no truncation exclusions','metrics':metrics,'overlap':overlap,'union_conflicts':dict(conflicts),'majority_status_counts':dict(majority),'input_sha256':file_hashes,'checkpoint_identity_sha256':checkpoint_hashes,'dev_sha256':sha(w/'pilot/data/dev.jsonl'),'evaluator_sha256':sha(w/'pilot/evaluator/tier2_eval_independent.py')}
 (a.output/'audit.json').write_text(json.dumps(payload,indent=2)+'\n')
 with (a.output/'metrics.csv').open('w',newline='') as f:
  fields=['configuration','P','R','micro_F1','macro_F1','tp','fp','fn']; writer=csv.DictWriter(f,fieldnames=fields,lineterminator='\n');writer.writeheader()
  for name,m in metrics.items():writer.writerow({'configuration':name,**{k:m[k] for k in fields[1:]}})
 with (a.output/'union_predictions.jsonl').open('w') as f:
  for k,es in unions.items():f.write(json.dumps({'doc_id':k,'predictions':es})+'\n')
 print(json.dumps({'metrics':{n:{k:m[k] for k in ('P','R','micro_F1','tp','fp','fn')} for n,m in metrics.items()},'overlap':overlap},indent=2))
if __name__=='__main__':main()
