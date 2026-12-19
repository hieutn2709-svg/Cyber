"""Transparent, non-destructive merge; never silently vote away label conflicts."""
from .contracts import validate_document,ContractError


def reconcile_strict(records: list[dict])->dict:
    if not records:
        raise ContractError('no records')
    text=records[0]['text']; key=records[0]['sentence_key']
    for r in records:
        validate_document(r,require_predictions=True)
        if r['sentence_key']!=key or r['text']!=text:
            raise ContractError('same sentence_key and raw text required')
    merged={}; prov={}
    for r in records:
        branch=r.get('run',{}).get('branch') or 'UNKNOWN'
        for e in r['predictions']:
            k=(e['start'],e['end'],e['label'])
            merged.setdefault(k,e)
            prov.setdefault(k,[]).append(branch)
    byspan={}
    for s,e,l in merged:
        byspan.setdefault((s,e),set()).add(l)
    conflicts=[{'start':s,'end':e,'labels':sorted(labels)} for (s,e),labels in sorted(byspan.items()) if len(labels)>1]
    res={'sentence_key':key,'text':text,'document_key_type':'sentence_key',
         'original_document_id_available':False,
         'predictions':sorted(merged.values(),key=lambda e:(e['start'],e['end'],e['label'])),
         'provenance_by_span':[{'start':s,'end':e,'label':l,'branches':prov[(s,e,l)]}
                               for s,e,l in sorted(merged)],
         'unresolved_conflicts':conflicts,'decision':'DIAGNOSTIC_ONLY_NO_MODEL_SELECTION'}
    return res
