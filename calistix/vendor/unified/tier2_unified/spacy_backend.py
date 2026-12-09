"""Read-only spaCy NER adapter; optional fixed 2000/300 character windows.

Windowing here is an independently tested research adapter. It is NOT claimed to
be bit-for-bit parity with the existing production's beam scoring/reconciliation.
"""
from __future__ import annotations
import hashlib
from pathlib import Path
from .contracts import ROOT,LABEL_SET,ContractError,confidence_none,sentence_key,validate_span

CHECKPOINT_ROOT = ROOT/'models/spacy'


def _sha256(path:Path)->str:
    hash_obj=hashlib.sha256()
    with path.open('rb') as fh:
        for block in iter(lambda: fh.read(1024*1024),b''):
            hash_obj.update(block)
    return hash_obj.hexdigest()


def fixed_windows(text:str, size:int=2000, overlap:int=300):
    if not 0<overlap<size:
        raise ValueError('overlap must be smaller than window size')
    if not text:
        return []
    windows=[]; start=0; idx=0
    while start<len(text):
        end=min(len(text),start+size)
        windows.append((idx,start,end,text[start:end]))
        if end==len(text): break
        start=end-overlap; idx+=1
    return windows


class SpacyAdapter:
    def __init__(self,seed:int=1, windowed:bool=True):
        if seed not in (1,42,2026):
            raise ValueError('only verified seeds 1, 42, 2026 are allowed')
        path=CHECKPOINT_ROOT/f'seed_{seed}'/'model-best'
        if not (path/'meta.json').exists():
            raise FileNotFoundError(f'missing supplied spaCy checkpoint: {path}')
        try:
            import spacy
        except ImportError as ex:
            raise RuntimeError('Install spaCy 3.8.x; see requirements.txt') from ex
        self.nlp=spacy.load(path)
        model_labels=set(self.nlp.get_pipe('ner').labels)
        if model_labels != LABEL_SET:
            raise ContractError('checkpoint taxonomy does not equal canonical 21-label taxonomy')
        self.seed=seed; self.windowed=windowed
        self.checkpoint_sha256=_sha256(path/'tok2vec/model')
        self.spacy_version=spacy.__version__
        self.training_spacy_version=str(self.nlp.meta.get('spacy_version','UNKNOWN'))

    def predict(self,row:dict)->dict:
        key=sentence_key(row); text=row['text']
        windows=fixed_windows(text) if self.windowed else [(0,0,len(text),text)]
        candidates={}; evidence=[]
        for idx,start,end,part in windows:
            doc=self.nlp(part)
            for ent in doc.ents:
                s=start+ent.start_char; e=start+ent.end_char
                rec={'start':s,'end':e,'label':ent.label_,'text':text[s:e],
                     'confidence':confidence_none()}
                validate_span(text,rec)
                keyent=(s,e,ent.label_)
                if keyent not in candidates:
                    candidates[keyent]=rec
                evidence.append({'window_id':idx,'window_char_start':start,'window_char_end':end,
                                 'start':s,'end':e,'label':ent.label_,
                                 'touches_window_edge':bool(s==start or e==end)})
        by_boundary={}; conflicts=[]
        for s,e,lab in candidates:
            by_boundary.setdefault((s,e),set()).add(lab)
        for (s,e),labs in by_boundary.items():
            if len(labs)>1:
                conflicts.append({'start':s,'end':e,'labels':sorted(labs),
                                  'reason':'same_span_different_label_not_resolved'})
        result={'sentence_key':key, 'document_key_type':'sentence_key',
                'original_document_id_available':False, 'text':text,
                'predictions':sorted(candidates.values(),key=lambda r:(r['start'],r['end'],r['label'])),
                'diagnostics':{'window_count':len(windows),'raw_window_mentions':len(evidence),
                               'exact_dedup_count':len(evidence)-len(candidates),
                               'conflicts':conflicts,'window_evidence':evidence},
                'run':{'branch':'person1_spacy_tok2vec','seed':self.seed,
                       'checkpoint_tok2vec_sha256':self.checkpoint_sha256,
                       'spacy_runtime_version':self.spacy_version,
                       'spacy_meta_compatibility':self.training_spacy_version,
                       'window_unit':'characters' if self.windowed else 'full_sentence',
                       'window_size':2000 if self.windowed else None,
                       'window_overlap':300 if self.windowed else None,
                       'confidence_type':'unavailable',
                       'research_only':True}}
        return result
