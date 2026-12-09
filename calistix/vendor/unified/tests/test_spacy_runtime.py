import pytest
from tier2_unified.spacy_backend import fixed_windows,SpacyAdapter
from tier2_unified.contracts import validate_document


def test_windows_cover_full_text_and_overlap():
    text='x'*5001
    rows=fixed_windows(text)
    assert rows[0][1:3]==(0,2000)
    assert rows[1][1]==1700
    assert rows[-1][2]==len(text)
    assert ''.join(x[3][:1] for x in rows)
    assert all(len(x[3])<=2000 for x in rows)
    assert rows[0][3]==text[:2000]


def test_window_bad_overlap():
    with pytest.raises(ValueError): fixed_windows('abc',size=300,overlap=300)


@pytest.fixture(scope='module')
def model():
    return SpacyAdapter(1)


def test_spacy_loads_real_checkpoint(model):
    assert model.checkpoint_sha256 and len(model.checkpoint_sha256)==64
    assert len(model.nlp.get_pipe('ner').labels)==21


def test_spacy_inference_real_labels_and_offsets(model):
    text='APT28 deployed PlugX and Cobalt Strike against Microsoft in Hanoi.'
    rec=model.predict({'source':'demo','sent_id':'1','text':text})
    validate_document(rec,require_predictions=True)
    assert rec['run']['research_only'] is True
    assert rec['run']['confidence_type']=='unavailable'
    for ent in rec['predictions']:
        assert ent['text']==text[ent['start']:ent['end']]
        assert ent['confidence']['value'] is None


def test_spacy_unicode_long_windows(model):
    text=('APT28 and PlugX. '*125)+'🔒 '+'XAgent from APT28.'
    rec=model.predict({'sentence_key':'demo:long','text':text})
    validate_document(rec,require_predictions=True)
    assert rec['diagnostics']['window_count']>=2
    assert all(e['text']==text[e['start']:e['end']] for e in rec['predictions'])
