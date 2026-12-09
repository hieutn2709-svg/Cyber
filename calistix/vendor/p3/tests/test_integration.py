import json, hashlib
import numpy as np
import pytest
from p3_integration import fuse_predictions,model_output,BIO,LABELS
from p3_integration.decoder import decode_windows,owner_fragment_audit,decode_crf
from p3_integration.evaluator import score_fused
from p3_integration.spacy_adapter import SpacyAdapter
from p3_integration.vendor.global_token_identity import IdentityBlocked
from p3_integration.fusion import sha_text
TEXT='APT28 used PlugX.'; DOC='demo:1'
A={'start':0,'end':5,'label':'threat-actor'}; B={'start':11,'end':16,'label':'malware'}; C={'start':11,'end':16,'label':'tool'}; D={'start':12,'end':16,'label':'malware'}
def env(mid,ents,family=None,ck=None,origin='SYNTHETIC_TEST',status='AVAILABLE'):
    return model_output(DOC,TEXT,mid,ents,model_family=family or mid,checkpoint_id=ck or mid+'-fixture',origin=origin,status=status)
def run(models,method='union',**kw):return fuse_predictions(models,TEXT,doc_id=DOC,method=method,**kw)
def three():return [env('person1_spacy',[A,A,B]),env('person2_transformer',[A,C]),env('third_fixture',[A,D])]
def test_union_conflicts_duplicates():
    r=run(three());assert len(r['entities'])==4 and len(r['duplicate_inputs'])==1
    assert r['entities'][0]['vote_count']==3 and r['entities'][0]['confidence'] is None
    assert {x['kind'] for x in r['conflicts']}=={'SAME_SPAN_DIFFERENT_LABEL','OVERLAPPING_SPANS'}
def test_majority():
    r=run(three(),'majority');assert r['majority_threshold']==2 and len(r['entities'])==1 and r['entities'][0]['label']=='threat-actor'
def test_missing():
    r=run(three()[:1]);assert r['status']=='PARTIAL_MISSING_MODELS' and len(r['entities'])==2
    assert run(three()[:1],'majority')['status']=='BLOCKED'
def test_two_models_majority_blocked():assert run(three()[:2],'majority')['status']=='BLOCKED'
def test_same_family():
    x=three();x[2]['model_family']=x[1]['model_family'];assert run(x,'majority')['status']=='BLOCKED';assert run(x)['entities'][0]['vote_count']==2
def test_same_checkpoint_different_family():
    x=three();x[2]['checkpoint_id']=x[1]['checkpoint_id'];
    with pytest.raises(ValueError,match='SAME_CHECKPOINT'):run(x)
def test_empty_success():
    r=run([env('person1_spacy',[]),env('person2_transformer',[])]);assert r['status']=='OK_RESEARCH_ONLY' and r['entities']==[]
def test_empty_input_blocked():assert run([])['status']=='BLOCKED'
def test_available_empty_distinguished():
    r=run([env('person1_spacy',[]),env('person2_transformer',[],status='BLOCKED')]);assert r['missing_required']=={'person2_transformer':'BLOCKED'}
def test_single():
    r=run(three(),'single',single_model='person1_spacy');assert len(r['entities'])==2 and r['entities'][0]['source_models']==['person1_spacy']
def test_comparison():
    r=run(three(),'comparison');assert not r['entities'] and len(r['comparison'])==4
def test_conflict_reporting():assert run(three(),'conflict_reporting')['conflicts']
@pytest.mark.parametrize('patch,match',[({'start':-1},'OFFSET'),({'end':99},'OFFSET'),({'label':'other'},'LABEL'),({'text':'bad'},'SUBSTRING'),({'doc_id':'wrong'},'DOC_ID'),({'start':True},'OFFSET')])
def test_invalid_entity(patch,match):
    with pytest.raises(ValueError,match=match):run([env('person1_spacy',[{**A,**patch}])])
def test_input_hash():
    x=three();x[0]['input_sha256']='x'
    with pytest.raises(ValueError,match='PROVENANCE'):run(x)
def test_mixed_origins():
    x=three();x[0]['origin']='REAL_INFERENCE'
    with pytest.raises(ValueError,match='MIXED'):run(x)
def test_canonical_score():
    r=run(three(),'majority');score=score_fused([dict(doc_id=DOC,text=TEXT,gold=[(0,5,'threat-actor'),(11,16,'malware')],fusion=r)]);assert (score['tp'],score['fp'],score['fn'])==(1,0,1)
def test_partial_eval_blocked():
    with pytest.raises(ValueError,match='INCOMPLETE'):score_fused([dict(doc_id=DOC,text=TEXT,gold=[],fusion=run(three()[:1]))])
# 6 content tokens, cap 4, overlap 2. Identical global ordinals in overlap only.
def fixture(text='abcdef'):
    fp='a'*64;meta=dict(text_sha256=sha_text(text),tokenizer_fingerprint=fp)
    def record(start,end):return dict(input_ids=[101]+list(range(10+start,10+end))+[102],offset_mapping=[[0,0]]+[[i,i+1] for i in range(start,end)]+[[0,0]],attention_mask=[1]*(end-start+2),special_tokens_mask=[1]+[0]*(end-start)+[1],**meta)
    ref=dict(record(0,6),special_count=2,truncation_side='right'); ws=[dict(record(0,4),window_id=0),dict(record(2,6),window_id=1)]
    logits=[]
    for w,start in zip(ws,[0,2]):
        a=np.zeros((6,len(BIO)));a[:,0]=5
        for i in range(4):
            if start+i in (2,3):a[i+1,BIO.index(('B-' if start+i==2 else 'I-')+'malware')]=12
        logits.append(a)
    return text,ws,ref,logits

def dec(tmp_path,encoder='roberta',edit=None):
    text,w,r,l=fixture();
    if edit:edit(w,r,l)
    return decode_windows(text,w,r,l,encoder=encoder,bio=BIO,tokenizer_fingerprint='a'*64,doc_id='fixture:2',model_id='person2_transformer',model_family='transformer_fixture',checkpoint_id='synthetic-fixture',origin='SYNTHETIC_TEST',receipt=tmp_path/'receipt.json',max_length=6,stride=2)
@pytest.mark.parametrize('encoder',['roberta','bert','securebert'])
def test_multwindow_decode(tmp_path,encoder):
    x=dec(tmp_path,encoder);assert [(e['start'],e['end'],e['label']) for e in x['predictions']]==[(2,4,'malware')]
    r=json.loads((tmp_path/'receipt.json').read_text());assert r['aggregation']['merged_tokens'][2]['merged_window_count']==2
@pytest.mark.parametrize('value',[float('nan'),float('inf'),float('-inf')])
def test_nonfinite(tmp_path,value):
    with pytest.raises(IdentityBlocked):dec(tmp_path,edit=lambda w,r,l:l[0].__setitem__((1,0),value))
    assert json.loads((tmp_path/'receipt.json').read_text())['status']=='BLOCKED'
def test_bad_identity(tmp_path):
    with pytest.raises(IdentityBlocked):dec(tmp_path,edit=lambda w,r,l:w[1]['input_ids'].__setitem__(1,999))
def test_report_only(tmp_path):
    def edit(w,r,l):l[1][1,0]=13
    dec(tmp_path,edit=edit);assert json.loads((tmp_path/'receipt.json').read_text())['aggregation']['label_conflicts']
def test_owner_masks():
    t,w,r,l=fixture();x=owner_fragment_audit(t,w,r,[(2,4,'malware')],encoder='roberta',max_length=6,stride=2);assert x['status']=='VERIFIED_RESEARCH_OWNER' and x['owner_ledger'][0]['owner_window']==0
    assert x['windows'][1]['labels'][1:3]==[-100,-100]
def test_crf_missing():
    with pytest.raises(RuntimeError,match='CRF_CHECKPOINT_NOT_AVAILABLE'):decode_crf()
def test_real_spacy():
    x=SpacyAdapter().predict('real:1','APT28 used PlugX malware in Ukraine.');assert x['origin']=='REAL_INFERENCE' and x['predictions'];assert all(e['text']=='APT28 used PlugX malware in Ukraine.'[e['start']:e['end']] for e in x['predictions'])
def test_flat_input_and_registry():
    m=env('person1_spacy',[]); flat=[{**{k:v for k,v in m.items() if k!='predictions'},**A}]; empty=env('person2_transformer',[])
    r=run(flat,model_registry=[empty]);assert r['status']=='OK_RESEARCH_ONLY' and len(r['entities'])==1 and r['active_models']==['person1_spacy','person2_transformer']
def test_same_encoder_group():
    x=three();x[1]['provenance']['encoder']='roberta';x[2]['provenance']['encoder']='roberta';assert run(x,'majority')['status']=='BLOCKED';assert run(x)['entities'][0]['vote_count']==2
def test_real_majority_requires_evidence():
    x=three()
    for m in x:m['origin']='SAVED_PREDICTIONS'
    assert run(x,'majority')['reason']=='MAJORITY_REQUIRES_DECLARED_INDEPENDENT_TRAINING_EVIDENCE'
    for m in x:m['provenance']['independent_training_evidence']='fixture reference only'
    assert run(x,'majority')['reason']=='MAJORITY_REQUIRES_ENCODER_LINEAGE'
    x[1]['provenance']['encoder']='roberta'
    assert run(x,'majority')['status']=='OK_RESEARCH_ONLY'
def test_decoded_duplicate_blocked(tmp_path):
    def edit(w,r,l):
        # Distinct token IDs/ordinals, same offsets. B/B produces two equal spans.
        r['offset_mapping'][4]=[2,3]
        w[0]['offset_mapping'][4]=[2,3];w[1]['offset_mapping'][2]=[2,3]
        for j,i in [(0,4),(1,2)]:l[j][i,BIO.index('B-malware')]=20
    with pytest.raises(IdentityBlocked,match='DECODED_SPAN_CONFLICT'):dec(tmp_path,edit=edit)
    x=json.loads((tmp_path/'receipt.json').read_text());assert x['span_events'][0]['kind']=='DUPLICATE' and x['effective_collision_events']
def test_unicode_fusion():
    text='🔒 ﬁ APT28';e={'start':4,'end':9,'label':'threat-actor'};m=model_output('unicode:1',text,'person1_spacy',[e],model_family='spacy_tok2vec',checkpoint_id='fixture',origin='SYNTHETIC_TEST')
    r=fuse_predictions([m],text);assert r['entities'][0]['text']=='APT28'
def test_securebert_trim(tmp_path):
    t='a bcde';wtext,ws,ref,logits=fixture(t)
    # Token 2 contains a leading space; effective span must strip it for SecureBERT.
    ref['offset_mapping'][3]=[1,3];ws[0]['offset_mapping'][3]=[1,3];ws[1]['offset_mapping'][1]=[1,3]
    result=decode_windows(t,ws,ref,logits,encoder='securebert',bio=BIO,tokenizer_fingerprint='a'*64,doc_id='fixture:trim',model_id='person2_transformer',model_family='transformer_fixture',checkpoint_id='fixture',origin='SYNTHETIC_TEST',receipt=tmp_path/'trim.json',max_length=6,stride=2)
    assert result['predictions'][0]['text']=='bc'
    merged=json.loads((tmp_path/'trim.json').read_text())['aggregation']['merged_tokens'];assert merged[2]['raw_offset']==[1,3] and merged[2]['effective_offset']==[2,3]
def test_report_only_eval_blocked():
    with pytest.raises(ValueError,match='REPORT_ONLY_NOT_SCORABLE'):score_fused([dict(doc_id=DOC,text=TEXT,gold=[],fusion=run(three(),'comparison'))])
