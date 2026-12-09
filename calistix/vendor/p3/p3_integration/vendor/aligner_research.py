"""Canonical, dependency-light alignment policy shared by G1, G2 and E0.

The tokenizer is assumed to be a *fast* Hugging Face tokenizer supplying offsets,
attention mask and special-token mask. All spans use Unicode code-point offsets.
Gold annotations are immutable. Unrepresentable spans are reported, never dropped.
"""
from collections import Counter

IGNORE = -100


def classify_coverage(offsets, start, end, attention=None, specials=None):
    """Status of one entity in ONE window, independent of other windows."""
    if attention is None:
        attention = [1] * len(offsets)
    if specials is None:
        specials = [0] * len(offsets)
    hits = [j for j, (s, e) in enumerate(offsets)
            if attention[j] and not specials[j] and e > s and s < end and e > start]
    if not hits:
        return {'status': 'NO_TOKEN_OVERLAP', 'hits': [], 'exact': False, 'fully_covered': False}
    left = min(offsets[j][0] for j in hits)
    right = max(offsets[j][1] for j in hits)
    full = left <= start and right >= end
    exact = full and left == start and right == end
    if full:
        status = 'FULL'
    elif left > start and right >= end:
        status = 'CUT_AT_START'
    elif left <= start and right < end:
        status = 'CUT_AT_END'
    else:
        status = 'CUT_BOTH'
    return {'status': status, 'hits': hits, 'exact': exact,
            'fully_covered': full, 'left': left, 'right': right}


def tokenizer_windows(tokenizer, text, max_length=512, stride=128, prefix=False):
    if max_length <= tokenizer.num_special_tokens_to_add(pair=False):
        raise ValueError('max_length too small for special tokens')
    content_capacity = max_length - tokenizer.num_special_tokens_to_add(pair=False)
    if not 0 <= stride < content_capacity:
        raise ValueError(f'stride={stride} must be < content_capacity={content_capacity}')
    kw = {'truncation': True, 'max_length': max_length,
          'return_offsets_mapping': True, 'return_special_tokens_mask': True,
          'padding': False}
    if not prefix:
        kw.update(stride=stride, return_overflowing_tokens=True)
    result = tokenizer(text, **kw)
    keys = ('input_ids', 'attention_mask', 'special_tokens_mask', 'offset_mapping')
    if prefix:
        return [{k: result[k] for k in keys}]
    return [{k: result[k][i] for k in keys} for i in range(len(result['input_ids']))]


def analyze_entity(windows, start, end):
    states = []
    for wi, w in enumerate(windows):
        z = classify_coverage(w['offset_mapping'], start, end,
                              w['attention_mask'], w['special_tokens_mask'])
        states.append({'window_id': wi, **z})
    exact = [z['window_id'] for z in states if z['exact']]
    full = [z['window_id'] for z in states if z['fully_covered']]
    return {
        'states': states, 'exact_window_ids': exact,
        'full_window_ids': full, 'owner_window': min(exact) if exact else None,
        'reason': None if exact else
            ('TOKEN_BOUNDARY_MISMATCH' if full else 'NO_FULL_WINDOW'),
    }


def assign_labels(windows, entities, label2id, source_text=None, *, decoder):
    """Single owner per exact Gold mention; other hits become IGNORE.

    Returns copies of windows with labels, one ledger row per entity, and a
    list of conflicts. No partially representable Gold mention is converted
    to O. When a token intersects two different mentions, this is a NO-GO
    conflict rather than letting the annotation order change the label.
    """
    if source_text is None or not isinstance(source_text,str):
        raise RuntimeError('Gold alignment requires raw source_text; fail loud')
    items = []
    for w in windows:
        z = {k: (list(v) if isinstance(v, list) else v) for k, v in w.items()}
        z['labels'] = [label2id['O'] if att and not sm and e > s else IGNORE
                       for (s, e), att, sm in zip(w['offset_mapping'],
                                               w['attention_mask'], w['special_tokens_mask'])]
        items.append(z)
    ledger = []
    touched = {}
    owners = {}
    conflicts = []
    for ei, (start, end, lab) in enumerate(entities):
        a = analyze_entity(windows, start, end)
        ledger.append({'entity_index': ei, 'start': start, 'end': end,
                       'label': lab, **a})
        owners[ei] = a['owner_window']
        for state in a['states']:
            wi = state['window_id']
            for j in state['hits']:
                touched.setdefault((wi, j), set()).add(ei)
    for (wi, j), entity_ids in touched.items():
        items[wi]['labels'][j] = IGNORE
        if len(entity_ids) > 1:
            conflicts.append({'reason': 'MULTIPLE_GOLD_MENTIONS_TOUCH_ONE_TOKEN',
                              'window_id': wi, 'token_index': j,
                              'entity_indices': sorted(entity_ids)})
    collisions = {(z['window_id'], z['token_index']) for z in conflicts}
    for ei, (start, end, lab) in enumerate(entities):
        owner = owners[ei]
        if owner is None:
            continue
        hits = ledger[ei]['states'][owner]['hits']
        for k, j in enumerate(hits):
            if (owner, j) not in collisions:
                items[owner]['labels'][j] = label2id[('B-' if k == 0 else 'I-') + lab]
    # Explicitly check each owner’s round-trip using the *complete* window
    # labels (not a synthetic one-mention window with missing neighbors).
    decoded = [decoder(w['offset_mapping'], w['labels'],
                                w['attention_mask'], w['special_tokens_mask'],
                                id2label={v: k for k, v in label2id.items()},
                                source_text=source_text, require_source_text=True) for w in items]
    for entry in ledger:
        owner = entry['owner_window']
        entry['roundtrip_pass'] = bool(owner is not None and
               (entry['start'], entry['end'], entry['label']) in decoded[owner])
        if owner is not None and not entry['roundtrip_pass']:
            entry['reason'] = 'OWNER_BIO_ROUNDTRIP_MISMATCH'
    return items, ledger, conflicts


def representability_summary(ledger, conflicts):
    status = Counter('PASS' if x['roundtrip_pass'] else x['reason'] for x in ledger)
    return dict(status), len(conflicts)


def find_inconsistent_overlap_offsets(windows):
    """Detect different token spans that intersect in character space across windows.

    Identical offset pairs are legitimate repeated tokens merged at inference.
    Intersecting *non-identical* intervals would make logit-based decoding
    ambiguous and must be stopped during G2, before expensive E0.
    """
    offsets = set()
    for w in windows:
        for (s,e),att,sm in zip(w['offset_mapping'],w['attention_mask'],w['special_tokens_mask']):
            if att and not sm and e > s:
                offsets.add((int(s),int(e)))
    ordered=sorted(offsets)
    conflicts=[]
    if not ordered:return conflicts
    largest=ordered[0]
    for current in ordered[1:]:
        if current[0] < largest[1]:
            conflicts.append({'reason':'OVERLAPPING_INCONSISTENT_TOKEN_OFFSETS',
                              'left':list(largest),'right':list(current)})
        if current[1]>largest[1]:largest=current
    return conflicts
