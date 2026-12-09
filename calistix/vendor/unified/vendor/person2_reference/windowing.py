from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple
from .data import Document, Entity

@dataclass
class Window:
    doc_id: str
    input_ids: List[int]
    attention_mask: List[int]
    offsets: List[Tuple[int, int]]
    labels_softmax: List[int]
    labels_crf: List[int]
    char_start: int
    char_end: int
    token_start: int
    token_end: int
    window_index: int


def _entity_token_ranges(offsets, entities):
    out = []
    for e in entities:
        idxs = [i for i,(s,t) in enumerate(offsets) if t > s and s < e.end and t > e.start]
        if idxs:
            out.append((min(idxs), max(idxs)+1, e))
    return out


def _safe_windows(n_tokens: int, capacity: int, overlap: int, entity_ranges=()):
    if n_tokens <= capacity:
        return [(0, n_tokens)]
    stride = max(0, min(overlap, capacity - 1))
    windows, start = [], 0
    while start < n_tokens:
        end = min(n_tokens, start + capacity)
        # Never cut through a gold span if the entity itself fits within one window.
        crossing = [(a,b) for a,b,_ in entity_ranges if a < end < b and b-a <= capacity]
        if crossing:
            a,b = min(crossing, key=lambda x: x[0])
            if a > start:
                end = a
            elif b - start <= capacity:
                end = b
        if end <= start:
            end = min(n_tokens, start + capacity)
        windows.append((start,end))
        if end >= n_tokens: break
        next_start = max(start + 1, end - stride)
        # Move an overlap boundary to an entity's start rather than splitting its span.
        for a,b,_ in entity_ranges:
            if a < next_start < b and b-a <= capacity:
                next_start = a if a > start else b
                break
        if next_start <= start: next_start = end
        start = next_start
    return windows


def make_document_windows(doc: Document, tokenizer, label2id: Dict[str, int], max_length: int = 256,
                          overlap_tokens: int = 64, use_gold_boundaries: bool = False,
                          window_strategy: str = "sliding") -> List[Window]:
    if max_length < 16:
        raise ValueError("max_length must be >=16 for NER.")
    encoded = tokenizer(doc.text, add_special_tokens=False, truncation=False, return_offsets_mapping=True)
    all_ids = list(encoded["input_ids"])
    all_offsets = [tuple(map(int, x)) for x in encoded["offset_mapping"]]
    if not all_ids:
        return []
    special_count = tokenizer.num_special_tokens_to_add(pair=False)
    capacity = max_length - special_count
    if capacity <= 0: raise ValueError("max_length leaves no room for text tokens.")
    if window_strategy not in {"sliding", "truncate"}:
        raise ValueError("window_strategy must be 'sliding' or 'truncate'.")
    # `truncate` reproduces the legacy Person-2 training policy: one prefix window.
    # `sliding` covers the full record with fixed, annotation-independent windows.
    if window_strategy == "truncate":
        windows_idx = [(0, min(len(all_ids), capacity))]
    else:
        # Use inference-identical, label-independent window boundaries by default.
        # Gold-aware boundaries are diagnostic only; they must never be used for the
        # standard comparison because inference does not know gold spans.
        ranges = _entity_token_ranges(all_offsets, doc.entities) if use_gold_boundaries else []
        windows_idx = _safe_windows(len(all_ids), capacity, overlap_tokens, ranges)
    label_names = {v:k for k,v in label2id.items()}
    o_id = label2id["O"]
    windows: List[Window] = []
    for wi,(a,b) in enumerate(windows_idx):
        content_ids = all_ids[a:b]
        # Fast tokenizers (including the pinned RoBERTa tokenizer) may reject
        # `return_special_tokens_mask=True` inside `prepare_for_model`, because the
        # fast implementation does not support the slow-tokenizer mask path when
        # `already_has_special_tokens=False`. We only need the mask to align offsets,
        # so request the model inputs without that mask and identify the contiguous
        # content-token block in the prepared single-sequence input instead.
        prepared = tokenizer.prepare_for_model(
            content_ids,
            add_special_tokens=True,
            truncation=False,
            padding=False,
            return_attention_mask=True,
            return_special_tokens_mask=False,
        )
        ids = list(prepared["input_ids"])
        attn = list(prepared.get("attention_mask", [1] * len(ids)))

        # For a single sequence, special tokens are added around the original token
        # sequence. Locate that exact sequence so content offsets remain aligned and
        # do not depend on tokenizer.get_special_tokens_mask's slow-tokenizer path.
        content_start = None
        content_len = len(content_ids)
        for candidate_start in range(0, len(ids) - content_len + 1):
            if ids[candidate_start:candidate_start + content_len] == content_ids:
                content_start = candidate_start
                break
        if content_start is None:
            raise RuntimeError(
                "Tokenizer did not preserve the window token sequence contiguously "
                "when adding special tokens; cannot align character offsets safely."
            )
        special = [1] * len(ids)
        for pos in range(content_start, content_start + content_len):
            special[pos] = 0
        content_offsets = all_offsets[a:b]
        offsets, offset_iter = [], iter(content_offsets)
        for is_special in special:
            offsets.append((0,0) if is_special else next(offset_iter, (0,0)))
        tags = [o_id] * len(ids)
        ignored_content_tokens = set()
        cstart = min((s for s,e in content_offsets if e>s), default=0)
        cend = max((e for s,e in content_offsets if e>s), default=0)
        # Train only on complete spans inside a window. If an entity is cut by a fixed
        # window boundary, mark its visible tokens as unknown (-100) in that window so
        # they are not incorrectly taught as O. Another overlapping window may contain
        # the full entity and provide supervision. This keeps chunk boundaries independent
        # of gold labels, matching inference-time windowing.
        candidates = []
        for ent in doc.entities:
            intersects = ent.start < cend and ent.end > cstart
            if not intersects:
                continue
            tids = [i for i,(s,e) in enumerate(offsets) if e>s and s < ent.end and e > ent.start and not special[i]]
            if ent.start >= cstart and ent.end <= cend:
                if tids:
                    candidates.append((ent, tids))
            else:
                ignored_content_tokens.update(tids)
        # Flat BIO cannot represent nested/overlapping mentions. Prefer longer spans;
        # any conflicting token is masked instead of receiving contradictory labels.
        candidates.sort(key=lambda item: (-(item[0].end-item[0].start), item[0].start, item[0].label))
        occupied = set()
        conflict_tokens = set()
        for ent, content_tids in candidates:
            btag, itag = f"B-{ent.label}", f"I-{ent.label}"
            if btag not in label2id or itag not in label2id:
                ignored_content_tokens.update(content_tids)
                continue
            if not content_tids or any(i in occupied for i in content_tids):
                conflict_tokens.update(content_tids)
                continue
            for j, i in enumerate(content_tids):
                tags[i] = label2id[btag if j == 0 else itag]
                occupied.add(i)
        ignored_content_tokens.update(conflict_tokens)
        soft_labels = [tag if (not special[i] and i not in ignored_content_tokens) else -100 for i,tag in enumerate(tags)]
        # CRF loss supports partially observed sequences via known_mask; keep the same
        # ignored-token semantics for fair Softmax/CRF comparisons.
        crf_labels = [tag if (not special[i] and i not in ignored_content_tokens) else -100 for i,tag in enumerate(tags)]
        windows.append(Window(doc.doc_id, ids, attn, offsets, soft_labels, crf_labels, cstart, cend, a, b, wi))
    return windows
