"""Research-only global ordinal mapping; never authorizes G3 or training.

Reference = full, untruncated encoding of the same raw text using the same
pinned tokenizer, with added special tokens. Validate exact ordered subsequence
AND overflow schedule. ID+offset is a comparison signature, NOT identity.
Only proven shared global ordinals may receive an equal-weight mean.
No trim, decoder, label or Gold change in this independent aggregation branch.
"""
from collections import defaultdict
from numbers import Integral
import hashlib
import numpy as np

POLICY='PROPOSED_GLOBAL_ORDINAL_MEAN_STRICT_V1'

class IdentityBlocked(RuntimeError):
    def __init__(self,reason,**details):
        self.reason=reason;self.details=details
        super().__init__(f'{reason}: {details}')

def need(ok,reason,**details):
    if not ok:raise IdentityBlocked(reason,**details)

def integer(x):return isinstance(x,Integral) and not isinstance(x,(bool,np.bool_))
def text_sha(text):return hashlib.sha256(text.encode('utf-8')).hexdigest()

def sequence(w,text):
    """Keep all occurrences, including zero-width, special, pad, and raw/effective."""
    keys=('input_ids','offset_mapping','attention_mask','special_tokens_mask')
    need(all(k in w for k in keys),'MISSING_WINDOW_FIELDS')
    n=len(w['input_ids']);raw=w.get('raw_offset_mapping',w['offset_mapping'])
    need(n>0 and all(len(w[k])==n for k in keys) and len(raw)==n,'MALFORMED_WINDOW')
    out=[]
    for i,(tid,ro,eo,att,sp) in enumerate(zip(w['input_ids'],raw,w['offset_mapping'],w['attention_mask'],w['special_tokens_mask'])):
        need(integer(tid) and tid>=0,'INVALID_TOKEN_ID',token_index=i)
        for off in (ro,eo):
            need(len(off)==2 and all(integer(x) for x in off) and 0<=off[0]<=off[1]<=len(text),'INVALID_OFFSET',token_index=i,offset=list(off))
        need(att in (0,1) and sp in (0,1),'INVALID_MASK',token_index=i)
        # Independent from effective-offset proposal: no implicit normalization.
        need(tuple(ro)==tuple(eo),'EFFECTIVE_OFFSET_POLICY_NOT_IN_THIS_BRANCH',token_index=i)
        out.append(dict(token_index=i,token_id=int(tid),raw_offset=list(map(int,ro)),effective_offset=list(map(int,eo)),attention=int(att),special=int(sp)))
    return out

def signature(r):return (r['token_id'],*r['raw_offset'])
def partition(records):
    """Only outer inserted specials and right padding may be window-local.
    Interior specials/pad are never silently removed; they block mapping.
    Attended non-special zero-width tokens ARE content.
    """
    content=[i for i,r in enumerate(records) if r['attention'] and not r['special']]
    if content:
        a,b=content[0],content[-1]+1
        need(content==list(range(a,b)),'INTERIOR_SPECIAL_OR_PAD_BARRIER')
    else:
        # A zero-content sentence is not omitted. Conservative fail-loud.
        raise IdentityBlocked('NO_CONTENT_REFERENCE_OR_WINDOW')
    prefix=records[:a];suffix=records[b:];seen_pad=False
    need(all(r['attention'] and r['special'] for r in prefix),'INVALID_PREFIX_BARRIER')
    suffix_special=[]
    for r in suffix:
        if not r['attention']:seen_pad=True
        else:
            need(not seen_pad and r['special'],'INVALID_SUFFIX_BARRIER')
            suffix_special.append(r)
    return prefix,records[a:b],suffix_special

def prove_row(text,windows,reference,max_length=512,stride=128):
    """Reference/window records must be generated together by trusted adapter.
    Actual provenance is verified separately by preflight; pure unit tests may
    supply a synthetic reference. Do not treat metadata strings as asset proof.
    """
    need(isinstance(text,str),'RAW_TEXT_REQUIRED')
    need(reference.get('text_sha256')==text_sha(text),'REFERENCE_TEXT_MISMATCH')
    need(reference.get('truncation_side')=='right','UNSUPPORTED_TRUNCATION_SIDE')
    need(integer(max_length) and integer(stride) and max_length>0,'INVALID_WINDOW_CONFIG')
    fp=reference.get('tokenizer_fingerprint')
    need(isinstance(fp,str) and len(fp)==64 and all(c in '0123456789abcdef' for c in fp),'MISSING_TOKENIZER_FINGERPRINT')
    full=sequence(reference,text);pre,canonical,suf=partition(full)
    need(all(r['attention'] for r in full),'PADDED_CANONICAL_REFERENCE')
    cap=max_length-len(pre)-len(suf)
    need(cap>0 and 0<=stride<cap,'INVALID_STRIDE_OR_CAPACITY')
    need(reference.get('special_count')==len(pre)+len(suf),'SPECIAL_COUNT_MISMATCH')
    seq=[signature(r) for r in canonical];n=len(seq);starts=[0]
    while starts[-1]+cap<n:starts.append(starts[-1]+cap-stride)
    need(len(windows)==len(starts),'WINDOW_COUNT_MISMATCH',expected=len(starts),actual=len(windows))
    need(all(integer(w.get('window_id')) for w in windows),'INVALID_WINDOW_ID')
    ordered=sorted(windows,key=lambda w:w['window_id'])
    need([w['window_id'] for w in ordered]==list(range(len(starts))),'WINDOW_IDS_NOT_CONTIGUOUS')
    index=defaultdict(list)
    for i,sig in enumerate(seq):index[sig].append(i)
    mapped=[];occurrences=[];boundary={};ranges=[]
    for w,start in zip(ordered,starts):
        wi=int(w['window_id']);need(w.get('tokenizer_fingerprint')==fp,'TOKENIZER_FINGERPRINT_MISMATCH',window_id=wi)
        need(w.get('text_sha256')==reference['text_sha256'],'WINDOW_TEXT_MISMATCH',window_id=wi)
        records=sequence(w,text);need(len(records)<=max_length,'WINDOW_LENGTH_EXCEEDS_CAPACITY',window_id=wi)
        p,c,s=partition(records)
        need([signature(r) for r in p]==[signature(r) for r in pre] and [signature(r) for r in s]==[signature(r) for r in suf],'SPECIAL_LAYOUT_MISMATCH',window_id=wi)
        signatures=[signature(r) for r in c]
        candidates=[i for i in index[signatures[0]] if seq[i:i+len(signatures)]==signatures]
        need(len(candidates)==1,'AMBIGUOUS_OR_MISSING_ORDERED_SLICE',window_id=wi,candidate_starts=candidates)
        end=min(start+cap,n)
        need(candidates[0]==start and len(c)==end-start,'OVERFLOW_SCHEDULE_MISMATCH',window_id=wi,expected=[start,end],observed=[candidates[0],candidates[0]+len(c)])
        mapping={r['token_index']:start+j for j,r in enumerate(c)}
        for r in records:
            o={**r,'window_id':wi,'global_ordinal':mapping.get(r['token_index']), 'role':'CONTENT' if r['token_index'] in mapping else 'LOCAL_BARRIER'}
            occurrences.append(o)
            if o['role']=='CONTENT':mapped.append(o)
        if wi==0:boundary['prefix']=[{**r,'window_id':wi} for r in p]
        if wi==len(starts)-1:boundary['suffix']=[{**r,'window_id':wi} for r in s]
        ranges.append({'window_id':wi,'global_start':start,'global_end_exclusive':end})
    need(set(r['global_ordinal'] for r in mapped)==set(range(n)),'UNCOVERED_GLOBAL_ORDINAL')
    return {'global_count':n,'occurrences':occurrences,'mapped':mapped,'boundary':boundary,'ranges':ranges,'reference_sha256':reference['text_sha256'],'tokenizer_fingerprint':fp}

def aggregate_proven_row(text,windows,reference,logits,bio,max_length=512,stride=128,*,proof_factory=prove_row):
    """Synthetic/preflight only. No training path calls this by default."""
    proof=proof_factory(text,windows,reference,max_length,stride)
    need(len(windows)==len(logits),'WINDOW_LOGITS_COUNT_MISMATCH')
    vectors={};argmax={}
    for w,v in zip(windows,logits):
        v=np.asarray(v);n=len(w['input_ids']);wi=int(w['window_id'])
        need(v.ndim==2 and v.shape[0]>=n and v.shape[1]==len(bio) and np.isfinite(v).all(),'INVALID_LOGITS',window_id=wi)
        for i in range(n):vectors[(wi,i)]=v[i].astype(np.float64);argmax[(wi,i)]=bio[int(v[i].argmax())]
    groups=defaultdict(list);collisions=[];by_offset=defaultdict(list);conflicts=[]
    for r in proof['occurrences']:
        k=(r['window_id'],r['token_index']);r['logits']=vectors[k].tolist();r['argmax_tag']=argmax[k]
        if r['global_ordinal'] is not None:
            groups[r['global_ordinal']].append(r);by_offset[tuple(r['raw_offset'])].append(r)
    for off,rs in by_offset.items():
        by_win=defaultdict(list)
        for r in rs:by_win[r['window_id']].append(r)
        for wi,items in by_win.items():
            if len(items)>1:collisions.append({'kind':'SAME_WINDOW_REPEATED_OFFSET_DISTINCT_ORDINALS','window_id':wi,'offset':off,'ordinals':[r['global_ordinal'] for r in items],'token_indices':[r['token_index'] for r in items],'token_ids':[r['token_id'] for r in items],'argmax_tags':[r['argmax_tag'] for r in items],'same_offset_tag_conflict':len({r['argmax_tag'] for r in items})>1,'same_offset_entity_label_conflict':len({r['argmax_tag'].split('-',1)[-1] for r in items})>1})
        ords=sorted(set(r['global_ordinal'] for r in rs))
        if len(ords)>1:collisions.append({'kind':'SAME_OFFSET_DISTINCT_GLOBAL_ORDINALS','offset':off,'ordinals':ords,'argmax_tags':sorted({r['argmax_tag'] for r in rs}),'same_offset_entity_label_conflict':len({r['argmax_tag'].split('-',1)[-1] for r in rs})>1})
    # Character overlaps of nonidentical intervals are recorded, never collapsed.
    unique=[rs[0] for _,rs in sorted(groups.items())];active=[]
    for r in sorted(unique,key=lambda x:(*x['raw_offset'],x['global_ordinal'])):
        a,b=r['raw_offset'];active=[l for l in active if l['raw_offset'][1]>a]
        if a==b:continue
        for l in active:
            if l['raw_offset']!=r['raw_offset']:
                collisions.append({'kind':'NONIDENTICAL_OFFSET_OVERLAP_DISTINCT_ORDINALS','left_ordinal':l['global_ordinal'],'right_ordinal':r['global_ordinal'],'left_offset':l['raw_offset'],'right_offset':r['raw_offset']})
        active.append(r)
    merged=[]
    entity=lambda tag:tag.split('-',1)[1] if '-' in tag else tag
    for ordinal,rs in sorted(groups.items()):
        need(len({r['window_id'] for r in rs})==len(rs),'SAME_WINDOW_ORDINAL_REUSED',ordinal=ordinal)
        need(len({(r['token_id'],tuple(r['raw_offset']),tuple(r['effective_offset']),r['attention'],r['special']) for r in rs})==1,'ORDINAL_METADATA_CONFLICT',ordinal=ordinal)
        tags=[r['argmax_tag'] for r in rs];v=np.mean([r['logits'] for r in rs],axis=0,dtype=np.float64)
        need(np.isfinite(v).all(),'NONFINITE_MERGED_LOGITS',ordinal=ordinal)
        if len(set(tags))>1:conflicts.append({'global_ordinal':ordinal,'tags':tags,'entity_label_conflict':len(set(map(entity,tags)))>1,'occurrences':[[r['window_id'],r['token_index']] for r in rs]})
        # Mean is an explicitly PROPOSED policy, not a signed operational policy.
        merged.append({**rs[0],'logits':v.tolist(),'argmax_tag':bio[int(v.argmax())],'argmax_tag_id':int(v.argmax()),'merged_window_count':len(rs),'source_occurrences':[[r['window_id'],r['token_index']] for r in rs]})
    def barrier(r):
        v=vectors[(r['window_id'],r['token_index'])]
        return {**r,'global_ordinal':None,'role':'CANONICAL_BOUNDARY','logits':v.tolist(),'argmax_tag':bio[int(v.argmax())],'argmax_tag_id':int(v.argmax()),'merged_window_count':1,'source_occurrences':[[r['window_id'],r['token_index']]]}
    # Only full-sequence outer special barriers appear in global decode. All local
    # window boundary specials and padding remain in the occurrence ledger.
    tokens=[barrier(r) for r in proof['boundary']['prefix']]+merged+[barrier(r) for r in proof['boundary']['suffix']]
    return tokens,{**proof,'policy':POLICY,'status':'RESEARCH_MAPPED_NOT_APPROVED','collisions':collisions,'label_conflicts':conflicts,'merged_tokens':merged,'local_barrier_count':sum(r['role']=='LOCAL_BARRIER' for r in proof['occurrences'])}

def aggregate_research(rows,windows,logits,bio,references,max_length=512,stride=128,*,proof_factory=prove_row):
    """Complete row accounting. Any blocked row stops entire decode, not dropped."""
    need(len(windows.items)==len(logits),'WINDOW_LOGITS_COUNT_MISMATCH')
    grouped=defaultdict(list)
    for w,v in zip(windows.items,logits):
        ri=w.get('row_id');need(integer(ri) and 0<=ri<len(rows),'INVALID_ROW_ID');grouped[ri].append((w,v))
    output={};reports={};blocked=[]
    for ri,row in enumerate(rows):
        try:
            need(ri in references and ri in grouped,'MISSING_ROW_REFERENCE_OR_WINDOW')
            ws,vs=zip(*grouped[ri]);output[ri],reports[ri]=aggregate_proven_row(row['text'],ws,references[ri],vs,bio,max_length,stride,proof_factory=proof_factory)
        except IdentityBlocked as e:blocked.append({'row_id':ri,'sentence_key':row.get('sentence_key'),'reason':e.reason,'details':e.details,'unmerged_windows':[w for w,v in grouped.get(ri,[])],'unmerged_logits':[np.asarray(v).tolist() for w,v in grouped.get(ri,[])]})
    report={'policy':POLICY,'scope':'RESEARCH_ONLY_NO_G3_APPROVAL','rows_total':len(rows),'rows_mapped':len(output),'rows_blocked':len(blocked),'blockers':blocked,'per_row':reports}
    if blocked:raise IdentityBlocked('CORPUS_HAS_BLOCKED_ROWS',report=report)
    return output,report
