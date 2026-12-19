import json
import pytest
from tier2_unified.contracts import validate_span,validate_document,ContractError,sentence_key,read_documents,ROOT


def test_labels_exact_21():
    from tier2_unified.contracts import LABELS
    assert len(LABELS)==21 and len(set(LABELS))==21


def test_sentence_key_not_document_id():
    assert sentence_key({'source':'APTNER','sent_id':7295,'text':'ok'})=='APTNER:7295'
    with pytest.raises(ContractError):
        sentence_key({'source':'APTNER','sent_id':1,'sentence_key':'APTNER:2'})


def test_unicode_codepoint_0_based_end_exclusive():
    text='🛡️APT28 \u200d and PlugX.'
    pos=text.index('APT28')
    validate_span(text,{'start':pos,'end':pos+5,'label':'threat-actor','text':'APT28'})
    with pytest.raises(ContractError):
        validate_span(text,{'start':pos+1,'end':pos+6,'label':'threat-actor','text':'APT28'})


def test_unicode_controls_not_normalized():
    text='APT\u000828 and X\u200dAgent'
    start=text.index('X'); end=len(text)
    validate_span(text,{'start':start,'end':end,'label':'malware','text':'X\u200dAgent'})


def test_reject_bad_boundaries_labels_confidence():
    for ent in [
        {'start':0,'end':0,'label':'malware'},
        {'start':-1,'end':1,'label':'malware'},
        {'start':0,'end':1,'label':'MALWARE'},
        {'start':True,'end':1,'label':'malware'},
        {'start':0,'end':1,'label':'malware','confidence':{'value':0.9,'type':'softmax','is_calibrated':True}},
    ]:
        with pytest.raises(ContractError): validate_span('a',ent)


def test_dev_input_is_valid_and_unique():
    rows=read_documents(ROOT/'data/dev.jsonl')
    assert len(rows)==1385


def test_empty_input_refused(tmp_path):
    f=tmp_path/'empty.jsonl';f.write_text('')
    with pytest.raises(ContractError): read_documents(f)
