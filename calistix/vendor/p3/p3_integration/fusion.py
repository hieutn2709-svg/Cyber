"""Research-only exact-span fusion. No training, confidence calibration or production wiring."""
from collections import defaultdict
from pathlib import Path
import hashlib,json,copy
LABELS=tuple(json.loads((Path(__file__).resolve().parents[1]/'configs/labels.json').read_text(encoding='utf-8')))
BIO=tuple(['O']+[p+'-'+l for l in LABELS for p in ('B','I')])
DEFAULT_REQUIRED=('person1_spacy','person2_transformer')
DEFAULT_OPTIONAL=('person3_crf',)

def sha_text(text):return hashlib.sha256(text.encode('utf-8')).hexdigest()
def require(ok,reason):
    if not ok: raise ValueError(reason)
def validate_entity(e,text,doc_id):
    require(isinstance(e,dict),'ENTITY_OBJECT_REQUIRED')
    s,t,l=e.get('start'),e.get('end'),e.get('label')
    require(type(s) is int and type(t) is int and 0<=s<t<=len(text),'INVALID_ENTITY_OFFSET')
    require(l in LABELS,'UNKNOWN_LABEL')
    require(e.get('doc_id',doc_id)==doc_id,'DOC_ID_MISMATCH')
    require('text' not in e or e['text']==text[s:t],'RAW_SUBSTRING_MISMATCH')
    return s,t,l

def model_output(doc_id,text,model_id,predictions,*,model_family,checkpoint_id,origin='REAL_INFERENCE',status='AVAILABLE',provenance=None):
    """One envelope per model, even when it predicts zero entities."""
    return dict(doc_id=doc_id,input_sha256=sha_text(text),model_id=model_id,model_family=model_family,checkpoint_id=checkpoint_id,status=status,origin=origin,predictions=predictions,provenance=provenance or {})

def flat_to_envelopes(entities,model_registry=()):
    """Flat entity input needs explicit model provenance. Registry can describe zero-output/missing models.
    Registry entries have the same envelope metadata (predictions omitted or empty).
    """
    meta_keys=('doc_id','input_sha256','model_id','model_family','checkpoint_id','origin','status','provenance')
    out={}
    for item in model_registry:
        m=copy.deepcopy(item);require(m.get('model_id') not in out,'DUPLICATE_MODEL_REGISTRY');require(not m.get('predictions'),'REGISTRY_PREDICTIONS_NOT_ALLOWED');m['predictions']=[];out[m.get('model_id')]=m
    for entity in entities:
        mid=entity.get('model_id');require(isinstance(mid,str) and bool(mid),'FLAT_MODEL_ID_REQUIRED')
        if mid not in out:
            require(all(k in entity for k in meta_keys),'FLAT_MODEL_METADATA_REQUIRED')
            out[mid]={**{k:copy.deepcopy(entity[k]) for k in meta_keys},'predictions':[]}
        else:
            require(all(k not in entity or entity[k]==out[mid].get(k) for k in meta_keys),'FLAT_MODEL_METADATA_MISMATCH')
        out[mid]['predictions'].append(copy.deepcopy(entity))
    return list(out.values())

def fuse_predictions(predictions,text,*,method='union',doc_id=None,required_models=DEFAULT_REQUIRED,optional_models=DEFAULT_OPTIONAL,single_model=None,model_registry=None):
    """List of model envelopes or flat entity records with model metadata; one raw text.
    Missing availability is not a negative vote. Family groups are conservative,
    caller-declared lineage; no claim of statistical independence is made.
    """
    require(isinstance(text,str) and isinstance(predictions,list),'INVALID_INPUT')
    require(method in ('single','union','majority','comparison','conflict_reporting'),'UNKNOWN_METHOD')
    require(all(isinstance(m,dict) for m in predictions),'PREDICTION_OBJECTS_REQUIRED')
    if model_registry is not None or (predictions and all('start' in x and 'predictions' not in x for x in predictions)):
        predictions=flat_to_envelopes(predictions,model_registry or ())
    ids={m.get('doc_id') for m in predictions}; require(len(ids)<=1,'MULTIPLE_DOC_IDS')
    if doc_id is None: doc_id=next(iter(ids),None)
    require(isinstance(doc_id,str) and bool(doc_id),'DOC_ID_REQUIRED')
    require(not (set(required_models)&set(optional_models)),'MODEL_REGISTRY_OVERLAP')
    all_models={}; groups=defaultdict(list); checkpoint_groups={}; evidence=defaultdict(list); duplicates=[]; unavailable={}
    origins=set()
    for m in predictions:
        mid=m.get('model_id'); require(isinstance(mid,str) and bool(mid) and mid not in all_models,'INVALID_OR_DUPLICATE_MODEL_ID')
        require(m.get('doc_id')==doc_id and m.get('input_sha256')==sha_text(text),'INPUT_PROVENANCE_MISMATCH')
        require(isinstance(m.get('predictions'),list),'ENTITY_LIST_REQUIRED'); require(isinstance(m.get('provenance'),dict),'PROVENANCE_REQUIRED')
        all_models[mid]=m
        if m.get('status')!='AVAILABLE':
            require(m.get('status') in ('NOT_AVAILABLE','BLOCKED','FAILED') and not m['predictions'],'INVALID_UNAVAILABLE_MODEL'); unavailable[mid]=m['status']; continue
        family=m.get('model_family'); ck=m.get('checkpoint_id'); origin=m.get('origin')
        require(isinstance(family,str) and bool(family) and isinstance(ck,str) and bool(ck),'MODEL_LINEAGE_REQUIRED')
        require(origin in ('REAL_INFERENCE','SYNTHETIC_TEST','SAVED_PREDICTIONS'),'ORIGIN_REQUIRED'); origins.add(origin)
        # Known encoder variants share a vote even if callers use different family aliases.
        enc=m['provenance'].get('encoder')
        if enc in ('roberta','bert','securebert'):family='transformer:'+enc
        if mid=='person1_spacy':family='spacy_tok2vec'
        require(ck not in checkpoint_groups or checkpoint_groups[ck]==family,'SAME_CHECKPOINT_DIFFERENT_FAMILY'); checkpoint_groups[ck]=family; groups[family].append(mid)
        seen=set()
        for i,e in enumerate(m['predictions']):
            key=validate_entity(e,text,doc_id)
            if key in seen:duplicates.append({'model_id':mid,'span':list(key),'input_index':i})
            seen.add(key); evidence[key].append({'model_id':mid,'model_family':family,'checkpoint_id':ck,'input_index':i,'entity':copy.deepcopy(e)})
    require(not ('SYNTHETIC_TEST' in origins and len(origins)>1),'MIXED_SYNTHETIC_REAL_INPUTS')
    active=sorted(mid for mids in groups.values() for mid in mids)
    missing={m:unavailable.get(m,'NOT_PROVIDED') for m in required_models if m not in active}
    optional={m:unavailable.get(m,'NOT_PROVIDED') for m in optional_models if m not in active}
    conflicts=[]; flags=defaultdict(set); keys=sorted(evidence)
    for i,k in enumerate(keys):
        for h in keys[i+1:]:
            if h[0]>=k[1]:break
            if (k[:2]==h[:2]):kind='SAME_SPAN_DIFFERENT_LABEL'
            elif max(k[0],h[0])<min(k[1],h[1]):kind='OVERLAPPING_SPANS'
            else:continue
            flags[k].add(kind);flags[h].add(kind);conflicts.append({'kind':kind,'left':list(k),'right':list(h),'left_sources':sorted({e['model_id'] for e in evidence[k]}),'right_sources':sorted({e['model_id'] for e in evidence[h]})})
    for d in duplicates:flags[tuple(d['span'])].add('DUPLICATE_INPUT')
    threshold=len(groups)//2+1; reason=None
    if not active:reason='NO_AVAILABLE_MODELS'
    if method=='majority' and (missing or len(groups)<3 or any(len(v)>1 for v in groups.values())):reason='MAJORITY_REQUIRES_3_DISTINCT_FAMILIES_AND_ALL_REQUIRED_MODELS'
    if method=='majority' and origins-{'SYNTHETIC_TEST'} and any(mid in ('person2_transformer','person3_crf') and all_models[mid]['provenance'].get('encoder') not in ('roberta','bert','securebert') for mid in active):reason='MAJORITY_REQUIRES_ENCODER_LINEAGE'
    if method=='majority' and origins-{'SYNTHETIC_TEST'} and any(not isinstance(all_models[mid]['provenance'].get('independent_training_evidence'),str) or not all_models[mid]['provenance']['independent_training_evidence'].strip() for mid in active):reason='MAJORITY_REQUIRES_DECLARED_INDEPENDENT_TRAINING_EVIDENCE'
    if method=='single' and single_model not in active:reason='SINGLE_MODEL_NOT_AVAILABLE'
    out=[]; comparison=[]
    for key in keys:
        es=evidence[key]; sources=sorted({e['model_id'] for e in es}); families=sorted({e['model_family'] for e in es}); s,e,l=key
        rec=dict(doc_id=doc_id,start=s,end=e,label=l,text=text[s:e],source_models=sources,vote_count=len(families),conflict_status='|'.join(sorted(flags[key])) if flags[key] else 'NONE',fusion_method=method,confidence_status='UNCALIBRATED',confidence=None,source_evidence=es)
        comparison.append({**rec,'present_in':sources,'absent_in_available':sorted(set(active)-set(sources))})
        if reason or method in ('comparison','conflict_reporting'):continue
        if method=='majority' and len(families)<threshold:continue
        if method=='single':
            if single_model not in sources:continue
            rec['source_models']=[single_model];rec['vote_count']=1;rec['source_evidence']=[x for x in es if x['model_id']==single_model]
        out.append(rec)
    return dict(status='BLOCKED' if reason else ('PARTIAL_MISSING_MODELS' if missing else 'OK_RESEARCH_ONLY'),reason=reason,doc_id=doc_id,input_sha256=sha_text(text),method=method,active_models=active,missing_required=missing,missing_optional=optional,unavailable_models=unavailable,declared_model_families=dict(groups),majority_threshold=threshold if method=='majority' else None,entities=out,comparison=comparison,conflicts=conflicts,duplicate_inputs=duplicates,model_provenance={k:{a:copy.deepcopy(v.get(a)) for a in ('status','model_family','checkpoint_id','origin','provenance')} for k,v in all_models.items()},origin=sorted(origins),research_only=True,production_eligible=False,G3='NO_GO')
