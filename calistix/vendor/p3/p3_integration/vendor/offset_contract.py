"""Preflight only: preserve raw token provenance; no averaging policy approved."""
from numbers import Integral
from collections import defaultdict

def validate_offsets(offsets,text):
    if not isinstance(text,str): raise TypeError('raw source_text required')
    for i,p in enumerate(offsets):
        if len(p)!=2 or any(not isinstance(x,Integral) or isinstance(x,bool) for x in p):
            raise ValueError(f'malformed offset token {i}: {p}')
        s,e=p
        if not 0<=s<=e<=len(text): raise ValueError(f'invalid offset token {i}: {p}; text length={len(text)}')

def validate_window(w,text):
    fields=['input_ids','offset_mapping','attention_mask','special_tokens_mask']
    if len({len(w[k]) for k in fields})!=1: raise ValueError('window length mismatch')
    validate_offsets(w['offset_mapping'],text)
    if 'raw_offset_mapping' in w:
        validate_offsets(w['raw_offset_mapping'],text)
        if len(w['raw_offset_mapping'])!=len(w['input_ids']): raise ValueError('raw/effective length mismatch')

def token_events(windows,text):
    events=[]; seen=set()
    for wi,w in enumerate(windows):
        validate_window(w,text)
        wid=w.get('window_id',wi)
        if wid in seen: raise ValueError('duplicate window ID')
        seen.add(wid)
        for i,(p,tid,att,sp) in enumerate(zip(w['offset_mapping'],w['input_ids'],w['attention_mask'],w['special_tokens_mask'])):
            s,e=p
            if att and not sp and e>s:
                events.append(dict(window_id=wid,token_index=i,token_id=int(tid),offset=[int(s),int(e)],raw_offset=list(w.get('raw_offset_mapping',w['offset_mapping'])[i])))
    return events

def offset_events(windows,text):
    """Each pair has distinct provenance. Never infer identity from an offset."""
    records=sorted(token_events(windows,text),key=lambda x:(*x['offset'],x['window_id'],x['token_index']))
    active=[];events=[]
    for r in records:
        s,e=r['offset'];active=[x for x in active if x['offset'][1]>s]
        for l in active:
            same=l['window_id']==r['window_id'];identical=l['offset']==r['offset'];sameid=l['token_id']==r['token_id']
            kind=('SAME_WINDOW_REPEATED_OFFSET' if identical else 'SAME_WINDOW_NONIDENTICAL_OVERLAP') if same else ('CROSS_WINDOW_SAME_OFFSET_SAME_ID_UNAPPROVED' if identical and sameid else 'CROSS_WINDOW_SAME_OFFSET_DIFFERENT_ID' if identical else 'CROSS_WINDOW_NONIDENTICAL_OVERLAP')
            events.append({'kind':kind,'left':l,'right':r})
        active.append(r)
    return events

def require_legacy_aggregation_safe(windows,text):
    # The legacy aggregator discards token identity; do not allow ambiguity.
    events=offset_events(windows,text)
    if events: raise RuntimeError(f'E0_BLOCKED_PENDING_AGGREGATION_POLICY: {events[:5]} (total={len(events)})')
