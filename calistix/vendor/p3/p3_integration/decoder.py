"""Pre-tokenized Softmax bridge to audited encoder-specific research modules."""
from collections import defaultdict
import copy
from .fusion import BIO,validate_entity,model_output,require
from .vendor import bio_offsets,decoder_roberta,decoder_securebert
from .vendor.dual_offset_contract import RAW,TRIM,prove_dual
from .vendor.global_token_identity import aggregate_proven_row,IdentityBlocked,need
from .vendor.aligner_research import assign_labels
from .vendor.decoded_span_audit import span_events,write_atomic
DECODERS={'roberta':(RAW,decoder_roberta.decode_bio_spans),'bert':(RAW,bio_offsets.decode_bio_spans),'securebert':(TRIM,decoder_securebert.decode_bio_spans)}

def tokenize_windows(tokenizer,text,tokenizer_fingerprint,max_length=512,stride=128):
    """Caller supplies locally loaded fast tokenizer and independently verified fingerprint."""
    from .fusion import sha_text
    require(getattr(tokenizer,'is_fast',False),'FAST_TOKENIZER_REQUIRED')
    kw=dict(add_special_tokens=True,padding=False,return_attention_mask=True,return_special_tokens_mask=True,return_offsets_mapping=True,verbose=False)
    r=tokenizer(text,truncation=False,**kw);v=tokenizer(text,truncation=True,max_length=max_length,stride=stride,return_overflowing_tokens=True,**kw)
    fields=('input_ids','attention_mask','special_tokens_mask','offset_mapping');meta=dict(text_sha256=sha_text(text),tokenizer_fingerprint=tokenizer_fingerprint)
    ref={**{k:r[k] for k in fields},**meta,'special_count':tokenizer.num_special_tokens_to_add(pair=False),'truncation_side':tokenizer.truncation_side}
    return [{**{k:v[k][i] for k in fields},**meta,'window_id':i} for i in range(len(v['input_ids']))],ref

def effective_collision_events(merged):
    """Audit distinct ordinals in effective coordinates; never merge based on offset."""
    groups=defaultdict(list);events=[];active=[]
    for r in merged:groups[tuple(r['effective_offset'])].append(r['global_ordinal'])
    for off,ords in groups.items():
        if len(ords)>1:events.append({'kind':'EFFECTIVE_OFFSET_DISTINCT_ORDINALS','offset':list(off),'ordinals':ords})
    for r in sorted(merged,key=lambda r:(*r['effective_offset'],r['global_ordinal'])):
        a,b=r['effective_offset'];active=[x for x in active if x['effective_offset'][1]>a]
        if a==b:continue
        for x in active:
            if x['effective_offset']!=r['effective_offset']:events.append({'kind':'NONIDENTICAL_EFFECTIVE_OVERLAP','left_ordinal':x['global_ordinal'],'right_ordinal':r['global_ordinal'],'left_offset':x['effective_offset'],'right_offset':r['effective_offset']})
        active.append(r)
    return events

def decode_windows(text,windows,reference,logits,*,encoder,bio,tokenizer_fingerprint,doc_id,model_id,model_family,checkpoint_id,origin,receipt,max_length=512,stride=128):
    """Only exact canonical BIO ordering accepted. Source/checkpoint identity is caller-attested.
    Receipt path must be fresh. No Gold constraints applied to inference.
    """
    from pathlib import Path
    if Path(receipt).exists():raise ValueError('FRESH_RECEIPT_REQUIRED')
    try:
        need(encoder in DECODERS,'UNKNOWN_ENCODER');need(tuple(bio)==BIO,'BIO_MAPPING_MISMATCH');need(reference.get('tokenizer_fingerprint')==tokenizer_fingerprint,'REFERENCE_FINGERPRINT_MISMATCH')
        policy,dec=DECODERS[encoder]; pf=lambda t,w,r,m,s:prove_dual(t,w,r,policy,m,s)
        tokens,ledger=aggregate_proven_row(text,windows,reference,logits,list(bio),max_length,stride,proof_factory=pf)
        spans=dec([t['effective_offset'] for t in tokens],[t['argmax_tag'] for t in tokens],[t['attention'] for t in tokens],[t['special'] for t in tokens],source_text=text,require_source_text=True)
        events=span_events(spans)
        report=dict(status='BLOCKED_DECODED_SPAN_CONFLICT' if events else 'VERIFIED_RESEARCH_DECODE',encoder=encoder,doc_id=doc_id,checkpoint_id=checkpoint_id,tokenizer_fingerprint=tokenizer_fingerprint,offset_policy=policy,aggregation=ledger,effective_collision_events=effective_collision_events(ledger['merged_tokens']),disagreement_policy='REPORT_ONLY',span_events=events,decoded_before_dedup=spans,G3='NO_GO')
        if events:write_atomic(receipt,report);raise IdentityBlocked('DECODED_SPAN_CONFLICT')
        entities=[dict(doc_id=doc_id,start=s,end=e,label=l,text=text[s:e]) for s,e,l in spans]
        for ent in entities:validate_entity(ent,text,doc_id)
        result=model_output(doc_id,text,model_id,entities,model_family=model_family,checkpoint_id=checkpoint_id,origin=origin,provenance={'encoder':encoder,'tokenizer_fingerprint':tokenizer_fingerprint,'offset_policy':policy,'decoder_receipt':str(receipt),'aggregation':'GLOBAL_ORDINAL_EQUAL_MEAN','fingerprint_verification':'CALLER_ATTESTED'})
        write_atomic(receipt,report);return result
    except Exception as exc:
        if not Path(receipt).exists():write_atomic(receipt,{'status':'BLOCKED','reason':getattr(exc,'reason',type(exc).__name__),'details':getattr(exc,'details',str(exc)),'encoder':encoder,'doc_id':doc_id,'G3':'NO_GO'})
        raise

def owner_fragment_audit(text,windows,reference,gold,*,encoder,max_length=512,stride=128):
    """Diagnostic supervision only, never applied to inference."""
    need(encoder in DECODERS,'UNKNOWN_ENCODER');policy,dec=DECODERS[encoder]
    proof=prove_dual(text,windows,reference,policy,max_length,stride)
    offsets={(o['window_id'],o['token_index']):o['effective_offset'] for o in proof['occurrences']}
    ws=sorted(copy.deepcopy(windows),key=lambda w:w['window_id'])
    for w in ws:
        w['raw_offset_mapping']=copy.deepcopy(w.get('raw_offset_mapping',w['offset_mapping']));w['offset_mapping']=[offsets[(w['window_id'],i)] for i in range(len(w['input_ids']))]
    for s,e,l in gold:validate_entity({'start':s,'end':e,'label':l},text,'audit')
    items,ledger,conflicts=assign_labels(ws,gold,{t:i for i,t in enumerate(BIO)},source_text=text,decoder=dec)
    checks=[];actual_all=[];expected_all=[]
    for w in items:
        w['loss_ignore_mask']=[x==-100 for x in w['labels']]
        wi=w['window_id'];actual=dec(w['offset_mapping'],w['labels'],w['attention_mask'],w['special_tokens_mask'],id2label=dict(enumerate(BIO)),source_text=text,require_source_text=True)
        expected=[(e['start'],e['end'],e['label']) for e in ledger if e['owner_window']==wi]
        actual_all.extend(actual);expected_all.extend(expected)
        checks.append({'window_id':wi,'missing':sorted(set(expected)-set(actual)),'extra':sorted(set(actual)-set(expected)),'duplicate_before_dedup':len(actual)-len(set(actual)),'span_events':span_events(actual)})
    missing=sorted(set(map(tuple,gold))-set(actual_all));extra=sorted(set(actual_all)-set(map(tuple,gold)));dup=len(actual_all)-len(set(actual_all))
    blocked=bool(conflicts or missing or extra or dup or len(expected_all)!=len(gold) or any(not e['roundtrip_pass'] for e in ledger) or any(x['missing'] or x['extra'] or x['duplicate_before_dedup'] or x['span_events'] for x in checks))
    return {'status':'BLOCKED' if blocked else 'VERIFIED_RESEARCH_OWNER','windows':items,'owner_ledger':ledger,'alignment_conflicts':conflicts,'proof':proof,'window_checks':checks,'missing':missing,'extra':extra,'duplicate_before_dedup':dup}

def decode_crf(*args,**kwargs):
    raise RuntimeError('CRF_CHECKPOINT_NOT_AVAILABLE: no trained transition matrix/encoder binding supplied')
