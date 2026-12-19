from .vendor.tier2_eval_independent import score
from .fusion import validate_entity,require

def score_fused(rows):
    """Explicit evaluation only; never evaluate a blocked or partial fusion as full ensemble."""
    docs=[]
    for row in rows:
        result=row['fusion'];require(result['status']=='OK_RESEARCH_ONLY','INCOMPLETE_FUSION_NOT_SCORABLE_AS_FULL_ENSEMBLE');require(result['method'] in ('single','union','majority'),'REPORT_ONLY_NOT_SCORABLE')
        doc=row['doc_id'];text=row['text'];require(result['doc_id']==doc,'DOC_ID_MISMATCH')
        from .fusion import sha_text
        require(result['input_sha256']==sha_text(text),'INPUT_SHA_MISMATCH')
        gold=[validate_entity(dict(start=s,end=e,label=l),text,doc) for s,e,l in row['gold']]
        preds=[validate_entity(e,text,doc) for e in result['entities']];docs.append((doc,gold,preds))
    return score(docs)
