"""SecureBERT SHADOW counterfactual, not an approved tokenizer fix.
Raw offsets, Gold, source_text and labels are kept unchanged in audit outputs.
Copies the offsets, strips only leading Unicode whitespace on nonempty spans.
A fully whitespace token is left unchanged; no Unicode normalization is used.
"""
def effective_offset_trim(source_text, offsets):
    if not isinstance(source_text, str):
        raise TypeError('Raw source_text required')
    effective=[]
    for offset in offsets:
        if len(offset)!=2: raise ValueError('Malformed offset')
        s,e=map(int, offset)
        if s<0 or e<s or e>len(source_text):
            raise ValueError('Outside source_text')
        new_s=s
        while new_s<e and source_text[new_s].isspace():new_s+=1
        effective.append((new_s if new_s<e else s,e))
    return effective
