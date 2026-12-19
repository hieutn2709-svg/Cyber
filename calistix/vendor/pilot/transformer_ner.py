"""Pilot-only local inference. No Gold, no downloads, no CRF or production adapter."""
from pathlib import Path
import os,json
from common import ROOT,CFG,BIO,ID2,encode,decode,sha,verify_manifest
class Predictor:
    def __init__(self,model_dir=None,device=None,verify=True):
        import torch
        from transformers import AutoTokenizer,AutoModelForTokenClassification
        self.torch=torch;self.path=Path(model_dir or ROOT/'model')
        if verify:verify_manifest(self.path)
        meta=json.loads((self.path/'pilot_model.json').read_text())
        if meta['status']!='PILOT_RESEARCH_ONLY' or meta['decision_id']!=CFG['decision_id'] or meta['revision']!=CFG['revision'] or meta['max_length']!=256 or meta['epochs_completed']!=2 or meta['production_eligible'] is not False:raise RuntimeError('Not a completed approved pilot')
        weights=self.path/'model.safetensors'
        if not weights.is_file() or sha(weights)!=meta['weights_sha256']:raise RuntimeError('Checkpoint integrity failure')
        self.model_id=meta['model_id'];self.device=torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
        self.tok=AutoTokenizer.from_pretrained(self.path,local_files_only=True,use_fast=True,trust_remote_code=False)
        self.model,info=AutoModelForTokenClassification.from_pretrained(self.path,local_files_only=True,use_safetensors=True,trust_remote_code=False,output_loading_info=True)
        if any(info.get(k) for k in ('missing_keys','unexpected_keys','mismatched_keys','error_msgs')):raise RuntimeError('Non-strict checkpoint load: '+str(info))
        if not self.tok.is_fast or self.tok.truncation_side!='right' or self.tok.padding_side!='right' or self.model.config.num_labels!=len(BIO) or self.model.config.id2label!=ID2 or self.model.config.label2id!={l:i for i,l in ID2.items()}:raise RuntimeError('Tokenizer/BIO contract mismatch')
        self.model.to(self.device).eval()
    def emissions(self,text,doc_id):
        if not isinstance(text,str) or not isinstance(doc_id,str) or not doc_id:raise ValueError('text str and nonempty doc_id required')
        e=encode(self.tok,text);full=encode(self.tok,text,False)
        x={k:self.torch.tensor([e[k]],device=self.device,dtype=self.torch.long) for k in ('input_ids','attention_mask')}
        with self.torch.inference_mode(): logits=self.model(**x).logits[0].float().cpu()
        if tuple(logits.shape)!=(len(e['input_ids']),len(BIO)) or not self.torch.isfinite(logits).all():raise RuntimeError('Invalid logits')
        return {'doc_id':doc_id,'model_id':self.model_id,'bio_labels':BIO,'window_policy':CFG['window_policy'],'truncated':len(full['input_ids'])>len(e['input_ids']),'full_token_count':len(full['input_ids']),**e,'emission_logits':logits.tolist()}
    def predict(self,text,doc_id):
        em=self.emissions(text,doc_id)
        tags=[max(range(len(row)),key=row.__getitem__) for row in em['emission_logits']]
        return decode(text,em,tags,doc_id,self.model_id)
_default=None
def _get():
    global _default
    if _default is None:_default=Predictor(os.environ.get('CALISTIX_PILOT_MODEL_DIR') or None)
    return _default
def predict(text,doc_id):return _get().predict(text,doc_id)
def emission_logits(text,doc_id):return _get().emissions(text,doc_id)
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--text',required=True);p.add_argument('--doc-id',required=True);p.add_argument('--model-dir',default=str(ROOT/'model'));p.add_argument('--device',default='cpu');a=p.parse_args()
    print(json.dumps(Predictor(a.model_dir,a.device).predict(a.text,a.doc_id),ensure_ascii=False,indent=2))
