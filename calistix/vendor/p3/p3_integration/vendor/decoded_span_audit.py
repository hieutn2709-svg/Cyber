"""Independent research-only audit/export wrapper. Never deletes or joins spans."""
import json, os, tempfile, math
from pathlib import Path
from collections import Counter

def span_events(spans):
    events=[]
    for i,(s,e,l) in enumerate(spans):
        for j,(a,b,k) in enumerate(spans[:i]):
            if (s,e)==(a,b):kind='DUPLICATE' if l==k else 'SAME_BOUNDARY_LABEL_CONFLICT'
            elif max(s,a)<min(e,b):kind='NONIDENTICAL_OVERLAPPING_DECODED_SPANS'
            else:continue
            events.append({'kind':kind,'left_index':j,'right_index':i,'left_span':[a,b,k],'right_span':[s,e,l]})
    return events

def json_safe_evidence(obj):
    """Encode nonfinite values for storage ONLY; never mutate inference inputs."""
    nonfinite=[]
    def walk(value,path):
        if isinstance(value,float) and not math.isfinite(value):
            kind='NaN' if math.isnan(value) else '+Inf' if value>0 else '-Inf'
            nonfinite.append({'path':list(path),'value':kind})
            return {'__nonfinite_float__':kind}
        if isinstance(value,dict):return {k:walk(v,path+[str(k)]) for k,v in value.items()}
        if isinstance(value,(list,tuple)):return [walk(v,path+[i]) for i,v in enumerate(value)]
        # NumPy values are present in diagnostics; convert scalars/arrays for JSON only.
        if type(value).__module__.startswith('numpy'):
            return walk(value.tolist(),path)
        return value
    safe=walk(obj,[])
    if nonfinite:
        if not isinstance(safe,dict):raise TypeError('Receipt must be object')
        if 'nonfinite_serialization' in safe:raise ValueError('Reserved receipt key')
        safe['nonfinite_serialization']={'encoding':'TAGGED_NONFINITE_FLOAT_V1','count':len(nonfinite),'locations':nonfinite,'inference_values_modified':False}
    return safe

def write_atomic(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=None
    try:
        with tempfile.NamedTemporaryFile(mode='w',encoding='utf-8',dir=path.parent,delete=False) as f:
            temp=f.name;json.dump(json_safe_evidence(obj),f,ensure_ascii=False,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
        os.replace(temp,path)
    finally:
        if temp and os.path.exists(temp):os.unlink(temp)

def audit_decoded(predictions,aggregation_report,path):
    # Do not use this as a filter. Persist every input row and full provenance first.
    events=[{'row_id':i,'events':span_events(spans)} for i,spans in enumerate(predictions)]
    blocked=[x for x in events if x['events']]
    report={'status':'REVIEW_REQUIRED' if blocked else 'AUDIT_COMPLETE_RESEARCH_ONLY','predictions_unmodified':predictions,'decoded_span_events':events,'aggregation_report':aggregation_report,'rows_total':len(predictions),'rows_with_span_conflict':len(blocked),'confidence_status':'UNCALIBRATED','G3':'NO_GO'}
    write_atomic(path,report)
    return report

class ResearchDecodeBlocked(RuntimeError):
    pass

def audit_research_inference(rows,windows,logits,bio,references,decoder,path,max_length=512,stride=128,*,strict=False,proof_factory=None):
    """Proposed standalone wrapper, not a replacement for evaluate/decode.
    All successful or blocked aggregation details persist before returning.
    The decoder is passed explicitly and no Gold tags/masks constrain inference.
    """
    from .global_token_identity import aggregate_research,IdentityBlocked
    try:
        tokens,report=aggregate_research(rows,windows,logits,bio,references,max_length,stride,**({"proof_factory":proof_factory} if proof_factory is not None else {}))
    except IdentityBlocked as exc:
        write_atomic(path,{'status':'BLOCKED_IDENTITY','reason':exc.reason,'details':exc.details,'G3':'NO_GO'})
        raise
    predictions=[]
    try:
        for i,row in enumerate(rows):
            ts=tokens[i]
            predictions.append(decoder([t['effective_offset'] for t in ts],[t['argmax_tag'] for t in ts],[t['attention'] for t in ts],[t['special'] for t in ts],source_text=row['text'],require_source_text=True))
    except Exception as exc:
        write_atomic(path,{'status':'BLOCKED_DECODE','error':repr(exc),'partial_predictions':predictions,'aggregation_report':report,'G3':'NO_GO'})
        raise
    result=audit_decoded(predictions,report,path)
    if strict and result['rows_with_span_conflict']:
        raise ResearchDecodeBlocked('SPAN_CONFLICT_POLICY_PENDING; see '+str(path))
    return predictions,result
