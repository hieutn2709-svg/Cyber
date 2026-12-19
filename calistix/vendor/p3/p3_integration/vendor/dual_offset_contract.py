"""PROPOSAL ONLY: adapter to existing raw global proof. No decoder/aligner/train edits.
Identity proof uses raw token sequence + unique ordered slice + schedule; effective
coordinates are independently validated, never used as identity. No Gold input.
"""
from .global_token_identity import prove_row, need, integer
from .effective_offset_trim import effective_offset_trim
from copy import deepcopy
RAW='RAW_IDENTITY_V1'
TRIM='SECUREBERT_LEADING_WHITESPACE_TRIM_V1'

def decorate(text, record, policy):
    need(policy in (RAW,TRIM),'UNKNOWN_EFFECTIVE_POLICY')
    raw=record.get('raw_offset_mapping',record['offset_mapping'])
    # Existing raw proof validates integral offsets/masks before effective trim.
    out=deepcopy(record); out['raw_offset_mapping']=deepcopy(raw)
    out['offset_mapping']=deepcopy(raw)
    return out

def expected_offsets(text, raw_record, policy):
    raw=[list(x) for x in raw_record['raw_offset_mapping']]
    return [list(x) for x in effective_offset_trim(text,raw)] if policy==TRIM else raw

def prove_dual(text,windows,reference,policy,max_length=512,stride=128):
    rr=decorate(text,reference,policy); ww=[decorate(text,w,policy) for w in windows]
    proof=prove_row(text,ww,rr,max_length,stride)
    # If caller supplied both spaces, require exactly the declared policy.
    records=[(reference,rr)]+list(zip(windows,ww)); effective={}
    for original,raw in records:
        ex=expected_offsets(text,raw,policy)
        if 'raw_offset_mapping' in original:
            need(all(len(x)==2 and all(integer(y) for y in x) for x in original['offset_mapping']),'INVALID_EFFECTIVE_OFFSET_TYPE')
            need([list(x) for x in original['offset_mapping']]==ex,'EFFECTIVE_POLICY_MISMATCH',window_id=original.get('window_id'))
        need(original.get('effective_policy',policy)==policy,'EFFECTIVE_POLICY_ID_MISMATCH')
        if 'window_id' in original: effective[original['window_id']]=ex
    # Proof occurrences are independent dicts; mapped elements reference them.
    by_ordinal={}
    ref_effective=expected_offsets(text,rr,policy)
    canonical=[e for e,a,s in zip(ref_effective,rr['attention_mask'],rr['special_tokens_mask']) if a and not s]
    for o in proof['occurrences']:
        e=effective[o['window_id']][o['token_index']];o['effective_offset']=e
        ordinal=o['global_ordinal']
        if ordinal is not None:
            need(canonical[ordinal]==e,'REFERENCE_EFFECTIVE_ORDINAL_MISMATCH',ordinal=ordinal)
            if ordinal in by_ordinal:need(by_ordinal[ordinal]==e,'EFFECTIVE_ORDINAL_MISMATCH',ordinal=ordinal)
            by_ordinal[ordinal]=e
    for side in ('prefix','suffix'):
        for o in proof['boundary'][side]:o['effective_offset']=effective[o['window_id']][o['token_index']]
    proof.update(effective_policy=policy, effective_by_ordinal=by_ordinal, scope='RESEARCH_ONLY_NO_POLICY_APPROVAL')
    return proof
