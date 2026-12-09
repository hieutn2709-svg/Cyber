import json,hashlib
import pytest
from tier2_unified.contracts import ROOT,ContractError,read_documents,write_jsonl
from tier2_unified.reconcile import reconcile_strict
from tier2_unified.eval_adapter import load_canonical,EXPECTED_EVAL_SHA,evaluate
from tier2_unified.transformer_backend import BIO_LABELS,TransformerE0Adapter


def r(predictions,text='APT28 PlugX'):
    return {'sentence_key':'r:1','text':text,'predictions':predictions,
            'run':{'branch':'x'},'original_document_id_available':False}


def test_reconcile_preserves_different_label_same_span():
    a={'start':0,'end':5,'label':'threat-actor','text':'APT28'}
    b={'start':0,'end':5,'label':'intrusion-set','text':'APT28'}
    result=reconcile_strict([r([a]),r([a,b])])
    assert len(result['predictions'])==2
    assert len(result['unresolved_conflicts'])==1
    assert result['decision']=='DIAGNOSTIC_ONLY_NO_MODEL_SELECTION'


def test_reconcile_never_silent_different_text():
    with pytest.raises(ContractError): reconcile_strict([r([]),r([],text='hi')])


def test_original_evaluator_hash_unchanged():
    p=ROOT/'vendor/person1_evaluator/tier2_eval_independent.py'
    assert hashlib.sha256(p.read_bytes()).hexdigest()==EXPECTED_EVAL_SHA
    assert load_canonical().score([('one',[(0,5,'tool')],[(0,5,'tool')])])['micro_F1']==100


def test_known_source_hashes():
    expected={'train.jsonl':'ba267cd227359e6803eee523d65de2f97de33b92d1a9067afc4503eb9587c863',
              'dev.jsonl':'7869c17378f23cc0ebf5ebc2932f414999ec6db8d8f3074a729e15bf9ee29462',
              'tier2_testcase_50_new.jsonl':'d064d65c0a457101a724370a8ced99029ea1323216d0004d3363bded645e74aa'}
    for filename,exp in expected.items():
        assert hashlib.sha256((ROOT/'data'/filename).read_bytes()).hexdigest()==exp


def test_evaluate_mismatch_fails_loud(tmp_path):
    g=tmp_path/'g.jsonl';p=tmp_path/'p.jsonl'
    g.write_text(json.dumps({'source':'foo','sent_id':1,'text':'test','entities':[]})+'\n')
    p.write_text(json.dumps({'sentence_key':'foo:2','text':'test','predictions':[]})+'\n')
    with pytest.raises(ContractError): evaluate(g,p)


def test_output_never_overwritten(tmp_path):
    f=tmp_path/'a.jsonl';write_jsonl([{'ok':True}],f)
    with pytest.raises(FileExistsError):write_jsonl([{'ok':True}],f)


def test_p2_not_fabricated():
    with pytest.raises(FileNotFoundError): TransformerE0Adapter('/this/path/not/exists')


def test_43_bio_tags():
    assert len(BIO_LABELS)==43 and BIO_LABELS[0]=='O'
