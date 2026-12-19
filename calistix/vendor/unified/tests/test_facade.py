import pytest
from tier2_unified.pipeline import Tier2Pipeline
from tier2_unified.contracts import ContractError


def test_facade_one_api_runs_checkpoint():
    pipe=Tier2Pipeline(backend='spacy',seed=1)
    rec=pipe.predict('APT28 deployed PlugX','demo:1')
    assert rec['sentence_key']=='demo:1'
    assert rec['run']['branch']=='person1_spacy_tok2vec'


def test_facade_disallows_unapproved_crf():
    with pytest.raises(ContractError): Tier2Pipeline(backend='transformer-e1')


def test_facade_rejects_no_transformer_checkpoint():
    with pytest.raises(ContractError): Tier2Pipeline(backend='transformer-e0')
