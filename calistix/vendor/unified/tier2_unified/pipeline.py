"""One public Python API for the three-person Tier-2 research integration.

Backend eligibility is explicit; all branches emit the same strict record shape.
No production scoring, Tier 3 calibration, voting or checkpoint selection.
"""
from .contracts import validate_document,ContractError
from .spacy_backend import SpacyAdapter
from .reconcile import reconcile_strict


class Tier2Pipeline:
    def __init__(self,backend='spacy',seed=1,spacy_windowed=False,
                 p2_checkpoint_dir=None,p2_max_length=512,p2_overlap_tokens=128,device='cpu'):
        if backend=='spacy':
            self.model=SpacyAdapter(seed=seed,windowed=spacy_windowed)
        elif backend=='transformer-e0':
            if not p2_checkpoint_dir:
                raise ContractError('P2 E0 checkpoint not provided; no Transformer model available')
            from .transformer_backend import TransformerE0Adapter
            self.model=TransformerE0Adapter(p2_checkpoint_dir,p2_max_length,p2_overlap_tokens,device)
        else:
            raise ContractError('Only spaCy and optional P2 E0 Softmax adapter are allowed; E1/CRF is NOT_OPEN')

    def predict(self,raw_text:str,sentence_key:str='user:0'):
        if not isinstance(raw_text,str) or not isinstance(sentence_key,str) or not sentence_key:
            raise ContractError('raw_text and sentence_key must be valid strings')
        source={'sentence_key':sentence_key,'text':raw_text}
        rec=self.model.predict(source)
        validate_document(rec,require_predictions=True)
        return rec

    def predict_records(self,rows):
        output=[];seen=set()
        for row in rows:
            key=validate_document(row)
            if key in seen:raise ContractError('duplicate sentence_key in input')
            seen.add(key)
            rec=self.model.predict(row)
            validate_document(rec,require_predictions=True)
            output.append(rec)
        return output

    @staticmethod
    def diagnostic_merge(records):
        return reconcile_strict(records)
