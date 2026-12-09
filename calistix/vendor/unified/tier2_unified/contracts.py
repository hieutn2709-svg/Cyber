"""Strict input/output contract for Tier 2, zero-based Unicode offsets.

`source:sent_id` is a sentence key, NOT an original document identifier.
No Unicode normalization, whitespace folding, or case transformation is allowed.
"""
from __future__ import annotations
import json
from pathlib import Path
from typing import Any

ROOT=Path(__file__).resolve().parents[1]
LABELS=tuple(json.loads((ROOT/'data/labels.json').read_text(encoding='utf-8')))
LABEL_SET=frozenset(LABELS)

class ContractError(ValueError):
    pass


def sentence_key(row: dict) -> str:
    if 'source' in row and 'sent_id' in row:
        source=row['source']
        if not isinstance(source,str) or not source or ':' in source:
            raise ContractError('source must be a nonempty string with no colon')
        key=f'{source}:{row["sent_id"]}'
        if 'sentence_key' in row and row['sentence_key'] != key:
            raise ContractError('sentence_key differs from source:sent_id')
    elif 'sentence_key' in row:
        key=row['sentence_key']
    elif 'doc_id' in row:
        key=row['doc_id']
    else:
        raise ContractError('missing sentence_key or source/sent_id')
    if not isinstance(key,str) or not key:
        raise ContractError('sentence_key must be a nonempty string')
    return key


def validate_span(raw_text: str, ent: dict) -> None:
    if not isinstance(ent,dict):
        raise ContractError('entity must be an object')
    s,e=ent.get('start'),ent.get('end')
    if isinstance(s,bool) or isinstance(e,bool) or not isinstance(s,int) or not isinstance(e,int):
        raise ContractError('span offsets must be integers')
    if not 0 <= s < e <= len(raw_text):
        raise ContractError(f'invalid span [{s},{e}) for text length {len(raw_text)}')
    lab=ent.get('label')
    if lab not in LABEL_SET:
        raise ContractError(f'noncanonical label: {lab!r}')
    if 'text' in ent and ent['text'] != raw_text[s:e]:
        raise ContractError('text[start:end] != span.text: raw Unicode offset mismatch')
    if 'confidence' in ent:
        conf=ent['confidence']
        if not isinstance(conf,dict):
            raise ContractError('confidence must be structured')
        val=conf.get('value')
        if val is not None and (isinstance(val,bool) or not isinstance(val,(int,float)) or not 0<=val<=1):
            raise ContractError('confidence.value must be 0..1 or null')
        if conf.get('is_calibrated') is not False:
            raise ContractError('research-only confidence must be explicitly uncalibrated')
        if not isinstance(conf.get('type'),str) or not conf.get('type'):
            raise ContractError('confidence.type is required')


def validate_document(row: dict, require_predictions:bool=False) -> str:
    if not isinstance(row,dict) or not isinstance(row.get('text'),str):
        raise ContractError('document must be an object with raw text string')
    key=sentence_key(row)
    if row.get('original_document_id_available') is True:
        raise ContractError('cannot claim original document ID is available without source evidence')
    for e in row.get('entities',[]):
        if isinstance(e,(list,tuple)) and len(e)>=3:
            e={'start':e[0],'end':e[1],'label':e[2]}
        validate_span(row['text'],e)
    if require_predictions and 'predictions' not in row:
        raise ContractError('prediction field is required')
    for e in row.get('predictions',[]):
        validate_span(row['text'],e)
    return key


def read_documents(path:Path, require_predictions:bool=False)->list[dict]:
    result=[]; seen=set()
    with Path(path).open(encoding='utf-8') as fh:
        for line_num,line in enumerate(fh,1):
            if not line.strip(): continue
            try:
                row=json.loads(line)
                key=validate_document(row,require_predictions)
            except (ValueError,TypeError,KeyError) as exc:
                raise ContractError(f'{path}:{line_num}: {exc}') from exc
            if key in seen:
                raise ContractError(f'duplicate sentence key: {key}')
            seen.add(key); result.append(row)
    if not result: raise ContractError('empty dataset')
    return result


def write_jsonl(rows, path):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        raise FileExistsError(f'Output exists (refusing overwrite): {path}')
    with path.open('w',encoding='utf-8',newline='\n') as fh:
        for row in rows:
            fh.write(json.dumps(row,ensure_ascii=False,sort_keys=True)+'\n')


def confidence_none():
    return {'value':None,'type':'unavailable','is_calibrated':False,'source':'not_in_spacy_handover'}
