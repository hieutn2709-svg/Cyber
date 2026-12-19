from pathlib import Path
import hashlib,json,sys,os,uuid,csv
from collections import Counter
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'scripts'))
from decoder_roberta import decode_bio_spans
CFG=json.loads((ROOT/'pilot_config.json').read_text())
LABELS=json.loads((ROOT/'configs/labels.json').read_text())
BIO=['O']+[f'{p}-{l}' for l in LABELS for p in ('B','I')]
ID2=dict(enumerate(BIO)); L2={s:i for i,s in ID2.items()}
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write_json(p,obj):
    p=Path(p); p.parent.mkdir(parents=True,exist_ok=True); tmp=p.with_name(p.name+'.tmp-'+uuid.uuid4().hex)
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');os.replace(tmp,p)
def verify_frozen():
    for n,h in CFG['frozen'].items():
        if sha(ROOT/n)!=h:raise RuntimeError('Frozen SHA mismatch: '+n)
def manifest(root,exclude=('MANIFEST_SHA256.csv',)):
    root=Path(root)
    return [{'path':p.relative_to(root).as_posix(),'size_bytes':p.stat().st_size,'sha256':sha(p)} for p in sorted(root.rglob('*')) if p.is_file() and p.relative_to(root).as_posix() not in exclude and '__pycache__' not in p.parts]
def write_manifest(root):
    root=Path(root); rows=manifest(root)
    with (root/'MANIFEST_SHA256.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=['path','size_bytes','sha256']);w.writeheader();w.writerows(rows)
    return rows
def verify_manifest(root):
    root=Path(root)
    with (root/'MANIFEST_SHA256.csv').open(newline='',encoding='utf-8') as f: rows=list(csv.DictReader(f))
    actual=manifest(root)
    expected=[{**r,'size_bytes':int(r['size_bytes'])} for r in rows]
    if sorted(expected,key=lambda r:r['path'])!=actual:raise RuntimeError('Manifest mismatch: '+str(root))
    return rows
def read_rows(split):
    rows=[]; seen=set()
    for line in (ROOT/f'data/{split}.jsonl').read_text(encoding='utf-8').splitlines():
        r=json.loads(line); k=f"{r['source']}:{r['sent_id']}";t=r['text'];g=[tuple(e) for e in r['entities']]
        if k in seen or len(g)!=len(set(g)):raise ValueError('Duplicate key or Gold '+k)
        seen.add(k)
        for s,e,l in g:
            if type(s)!=int or type(e)!=int or not 0<=s<e<=len(t) or l not in LABELS:raise ValueError('Invalid Gold '+k)
        rows.append({'doc_id':k,'text':t,'entities':g})
    expected={'train':(14103,28912),'dev':(1385,5359)}[split]
    if (len(rows),sum(len(r['entities']) for r in rows))!=expected:raise RuntimeError('Frozen count mismatch')
    return rows
def encode(tok,text,truncate=True):
    if not isinstance(text,str):raise TypeError('text must be str')
    enc=tok(text,add_special_tokens=True,truncation=truncate,**({'max_length':CFG['max_length']} if truncate else {}),return_offsets_mapping=True,return_special_tokens_mask=True,return_attention_mask=True,verbose=False)
    out={k:list(enc[k]) for k in ('input_ids','attention_mask','special_tokens_mask','offset_mapping')}
    out['offset_mapping']=[tuple(p) for p in out['offset_mapping']]
    for s,e in out['offset_mapping']:
        if not 0<=s<=e<=len(text):raise ValueError('Tokenizer offset outside raw text')
    return out
def content(enc):
    return [(i,int(tid),tuple(p)) for i,(tid,p,a,sp) in enumerate(zip(enc['input_ids'],enc['offset_mapping'],enc['attention_mask'],enc['special_tokens_mask'])) if a and not sp]
def alignment(text,gold,full,short):
    f=content(full); q=content(short)
    if [(tid,p) for _,tid,p in q]!=[(tid,p) for _,tid,p in f[:len(q)]]:raise RuntimeError('Right-truncation prefix mismatch')
    tags=[-100 if sp or not a or e<=s else 0 for (s,e),a,sp in zip(short['offset_mapping'],short['attention_mask'],short['special_tokens_mask'])]
    plans=[];stats=Counter();detail=[]; touched=Counter()
    for s,e,l in gold:
        hits=[j for j,(_,_,(a,b)) in enumerate(f) if a<b and a<e and s<b]
        idx=[q[j][0] for j in hits if j<len(q)]
        touched.update(idx)
        if hits and any(j>=len(q) for j in hits):reason='TRUNCATED_BY_MAX_LENGTH'
        elif not hits:reason='NO_TOKEN_OVERLAP'
        elif any(not(s<=f[j][2][0]<f[j][2][1]<=e) for j in hits):reason='TOKEN_BOUNDARY_MISMATCH'
        else:
            off=[short['offset_mapping'][i] for i in idx]; tt=[L2['B-'+l]]+[L2['I-'+l]]*(len(idx)-1)
            spans=decode_bio_spans(off,tt,[1]*len(idx),[0]*len(idx),ID2,source_text=text,require_source_text=True)
            reason='REPRESENTABLE' if spans==[(s,e,l)] else 'DECODE_NOT_EXACT'
        plans.append((s,e,l,idx,reason))
    for s,e,l,idx,reason in plans:
        if reason=='REPRESENTABLE' and any(touched[i]>1 for i in idx):reason='GOLD_TOKEN_CONFLICT'
        stats[reason]+=1;detail.append({'start':s,'end':e,'label':l,'reason':reason})
        if reason!='REPRESENTABLE':
            for i in idx:tags[i]=-100
    for d,(_,_,l,idx,_) in zip(detail,plans):
        if d['reason']=='REPRESENTABLE':
            for j,i in enumerate(idx):tags[i]=L2[('B-' if j==0 else 'I-')+l]
    if sum(stats.values())!=len(gold):raise AssertionError('Coverage accounting mismatch')
    return tags,stats,detail

def decode(text,enc,tags,doc_id,model_id):
    tags=[-100 if sp or not a or s==e else int(tag) for (s,e),a,sp,tag in zip(enc['offset_mapping'],enc['attention_mask'],enc['special_tokens_mask'],tags)]
    spans=decode_bio_spans(enc['offset_mapping'],tags,enc['attention_mask'],enc['special_tokens_mask'],ID2,source_text=text,require_source_text=True)
    rows=[{'doc_id':doc_id,'start':s,'end':e,'label':l,'text':text[s:e],'model_id':model_id,'confidence':None,'confidence_status':'UNCALIBRATED'} for s,e,l in sorted(set(spans))]
    validate_predictions(text,doc_id,rows,model_id);return rows

def validate_predictions(text,doc_id,rows,model_id):
    if not isinstance(doc_id,str) or not doc_id:raise ValueError('nonempty doc_id required')
    keys=set()
    for r in rows:
        s,e=r['start'],r['end'];k=(s,e,r['label'])
        if set(r)!={'doc_id','start','end','label','text','model_id','confidence','confidence_status'} or type(s)!=int or type(e)!=int or not 0<=s<e<=len(text) or r['label'] not in LABELS or r['text']!=text[s:e] or r['doc_id']!=doc_id or r['model_id']!=model_id or r['confidence'] is not None or r['confidence_status']!='UNCALIBRATED' or k in keys:raise ValueError('Invalid prediction: '+str(r))
        keys.add(k)
    return True
