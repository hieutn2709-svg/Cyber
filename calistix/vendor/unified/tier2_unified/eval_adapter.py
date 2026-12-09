"""Calls Person-1 exact-match evaluator unchanged, on full matching sentence keys."""
import hashlib,importlib.util
from pathlib import Path
from .contracts import ROOT,sentence_key,read_documents,ContractError
EV=ROOT/'vendor/person1_evaluator/tier2_eval_independent.py'
EXPECTED_EVAL_SHA='b7d164107b2f997772dcdf236a4a7d8182244b5842bfe1a234a062a7cee1a4a6'


def load_canonical():
    actual=hashlib.sha256(EV.read_bytes()).hexdigest()
    if actual!=EXPECTED_EVAL_SHA:
        raise RuntimeError(f'evaluator sha mismatch: {actual}')
    spec=importlib.util.spec_from_file_location('person1_canonical_evaluator',EV)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def evaluate(gold_path:Path,pred_path:Path):
    gold=read_documents(gold_path)
    pred=read_documents(pred_path,require_predictions=True)
    g={sentence_key(r):r for r in gold}; p={sentence_key(r):r for r in pred}
    if set(g)!=set(p):
        missing=list(set(g)-set(p))[:5];extra=list(set(p)-set(g))[:5]
        raise ContractError(f'sentence key mismatch, missing={missing}, extra={extra}')
    for key,row in g.items():
        if row['text']!=p[key]['text']:
            raise ContractError(f'raw text differs for {key}')
    rows=[]
    for key in g:
        anns=[]
        for e in g[key].get('entities',[]):
            if isinstance(e,dict): anns.append((e['start'],e['end'],e['label']))
            else: anns.append((e[0],e[1],e[2]))
        preds=[(e['start'],e['end'],e['label']) for e in p[key]['predictions']]
        rows.append((key,anns,preds))
    result=load_canonical().score(rows)
    result['dataset_sha256']=hashlib.sha256(Path(gold_path).read_bytes()).hexdigest()
    result['predictions_sha256']=hashlib.sha256(Path(pred_path).read_bytes()).hexdigest()
    result['evaluator_sha256']=EXPECTED_EVAL_SHA
    result['sentence_count']=len(rows)
    result['interpretation']='dev if dev input; synthetic50 only diagnostic; not independent holdout'
    return result
