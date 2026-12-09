"""OPTIONAL Person-2 Softmax research-checkpoint loader.

This is a ready adapter, NOT a supplied or approved trained P2 model.
CRF branch is intentionally gated pending G2/G3 and decoder audit.
All model files are loaded strictly from a user-supplied LOCAL checkpoint.
"""
from pathlib import Path
import hashlib,json
from .contracts import LABELS,ContractError,confidence_none,sentence_key,validate_span

BIO_LABELS=['O']+[f'{prefix}-{label}' for label in LABELS for prefix in ('B','I')]

class TransformerE0Adapter:
    def __init__(self,checkpoint_dir, max_length:int=512, overlap_tokens:int=128, device='cpu'):
        self.root=Path(checkpoint_dir)
        for p in ['head.pt','backbone/config.json','tokenizer/tokenizer_config.json','config.json']:
            if not (self.root/p).exists():
                raise FileNotFoundError(f'Cannot use P2 model: missing {self.root/p}')
        if not 0<=overlap_tokens<max_length-4 or max_length<16:
            raise ContractError('invalid token window')
        try:
            import torch
            from transformers import AutoTokenizer, AutoModel
            from vendor.person2_reference.modeling import ContextualNERModel
        except ImportError as e:
            raise RuntimeError('Install optional requirements-transformer.txt in a compatible Python environment') from e
        self.torch=torch;self.device=device
        self.tokenizer=AutoTokenizer.from_pretrained(self.root/'tokenizer',use_fast=True,local_files_only=True,trust_remote_code=False)
        if not self.tokenizer.is_fast:
            raise ContractError('fast tokenizer needed for exact char offsets')
        self.backbone=AutoModel.from_pretrained(self.root/'backbone',local_files_only=True,trust_remote_code=False)
        cap=getattr(self.backbone.config,'max_position_embeddings',None)
        if cap is not None and max_length>cap:
            raise ContractError(f'max_length {max_length} exceeds advertised position capacity {cap}')
        payload=torch.load(self.root/'head.pt',map_location='cpu',weights_only=True)
        if payload.get('mode')!='softmax':
            raise ContractError('CRF is NOT OPEN; E1 requires separate signed decoder/trace approval')
        if payload.get('labels')!=BIO_LABELS:
            raise ContractError('checkpoint BIO label order does not match canonical 21 labels')
        self.model=ContextualNERModel(self.backbone,len(BIO_LABELS),mode='softmax')
        self.model.classifier.load_state_dict(payload['classifier'],strict=True)
        self.model.to(device).eval()
        self.max_length=max_length; self.overlap_tokens=overlap_tokens
        self.head_sha256=hashlib.sha256((self.root/'head.pt').read_bytes()).hexdigest()

    def predict(self,row:dict)->dict:
        from vendor.person2_reference.data import Document
        from vendor.person2_reference.windowing import make_document_windows
        from vendor.person2_reference.predict import _decode_tags
        torch=self.torch;key=sentence_key(row);text=row['text']
        lab2id={v:i for i,v in enumerate(BIO_LABELS)}
        id2lab={i:v for i,v in enumerate(BIO_LABELS)}
        windows=make_document_windows(Document(key,text,[]),self.tokenizer,lab2id,
            max_length=self.max_length,overlap_tokens=self.overlap_tokens,
            use_gold_boundaries=False,window_strategy='sliding')
        best={};trace=[]; anomalies=[]
        with torch.no_grad():
            for w in windows:
                ids=torch.tensor([w.input_ids],dtype=torch.long,device=self.device)
                att=torch.tensor([w.attention_mask],dtype=torch.long,device=self.device)
                em=self.model(input_ids=ids,attention_mask=att)[0]
                probs=torch.softmax(em,dim=-1)
                path=em.argmax(dim=-1).cpu().tolist()
                selected=[float(probs[i,path[i]].item()) for i in range(len(path))]
                for i,(tag,(s,e)) in enumerate(zip(path,w.offsets)):
                    if e<=s: continue
                    name=id2lab[tag]
                    if name.startswith('I-'):
                        prev=id2lab[path[i-1]] if i else 'O'
                        if prev not in ('B-'+name[2:],'I-'+name[2:]):
                            anomalies.append({'window':w.window_index,'token_index':i,'issue':'ORPHAN_I',
                                              'tag':name,'start':s,'end':e})
                spans=_decode_tags(path,w.offsets,selected,id2lab)
                for sp in spans:
                    rec={'start':int(sp['start']),'end':int(sp['end']),'label':sp['label'],
                         'text':text[int(sp['start']):int(sp['end'])],
                         'confidence':{'value':float(sp['score']),'type':'emission_softmax_mean',
                                       'is_calibrated':False,'source':'emissions'}}
                    validate_span(text,rec)
                    k=(rec['start'],rec['end'],rec['label'])
                    if k not in best or rec['confidence']['value']>best[k]['confidence']['value']:
                        best[k]=rec
                    trace.append({'window_id':w.window_index,'start':rec['start'],'end':rec['end'],'label':rec['label']})
        byspan={}
        for s,e,lab in best:
            byspan.setdefault((s,e),set()).add(lab)
        conflicts=[{'start':s,'end':e,'labels':sorted(labs)} for (s,e),labs in byspan.items() if len(labs)>1]
        return {'sentence_key':key,'document_key_type':'sentence_key','original_document_id_available':False,
                'text':text,'predictions':sorted(best.values(),key=lambda x:(x['start'],x['end'],x['label'])),
                'diagnostics':{'window_count':len(windows),'raw_window_mentions':len(trace),
                               'raw_window_trace':trace,'orphan_bio':anomalies,
                               'conflicts_not_auto_resolved':conflicts},
                'run':{'branch':'person2_transformer_e0','checkpoint_head_sha256':self.head_sha256,
                       'window_unit':'subword_tokens','max_length':self.max_length,
                       'overlap_tokens':self.overlap_tokens,
                       'confidence_type':'emission_softmax_mean','is_calibrated':False,
                       'research_only':True,'model_selection_status':'NOT_APPROVED_BY_G3'}}
