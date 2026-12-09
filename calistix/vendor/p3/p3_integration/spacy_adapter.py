"""Read-only real checkpoint adapter; research-only fixed char window 2000/300."""
import hashlib,json
from pathlib import Path
from .fusion import LABELS,model_output,validate_entity,require
ROOT=Path(__file__).resolve().parents[1]
class SpacyAdapter:
    def __init__(self):
        import spacy
        prov=json.loads((ROOT/'configs/SOURCE_PROVENANCE.json').read_text());base=ROOT/'models/spacy_seed1'
        actual={str(p.relative_to(base)).replace('\\','/'):hashlib.sha256(p.read_bytes()).hexdigest() for p in base.rglob('*') if p.is_file()}
        require(actual==prov['spacy_files'],'SPACY_CHECKPOINT_MANIFEST_MISMATCH')
        self.checkpoint_id=hashlib.sha256(json.dumps(actual,sort_keys=True).encode()).hexdigest()
        self.nlp=spacy.load(base/'model-best');require(set(self.nlp.get_pipe('ner').labels)==set(LABELS),'TAXONOMY_MISMATCH');self.version=spacy.__version__
    def predict(self,doc_id,text):
        require(isinstance(text,str),'RAW_TEXT_REQUIRED');entities=[];windows=[];start=0
        while start<len(text):
            end=min(start+2000,len(text));d=self.nlp(text[start:end]);wi=len(windows);windows.append([start,end])
            for ent in d.ents:
                s=start+ent.start_char;e=start+ent.end_char;item=dict(doc_id=doc_id,start=s,end=e,label=ent.label_,text=text[s:e],window_id=wi);validate_entity(item,text,doc_id);entities.append(item)
            if end==len(text):break
            start=end-300
        return model_output(doc_id,text,'person1_spacy',entities,model_family='spacy_tok2vec',checkpoint_id=self.checkpoint_id,provenance={'seed':1,'independent_training_evidence':'models/spacy_seed1/run_info_SOURCE.json (spaCy seed 1 historical training)','spacy_version':self.version,'windows':windows,'window_size':2000,'overlap':300,'source':'verified historical research checkpoint','confidence':None})
