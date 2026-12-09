"""Exact char-span BIO decoder. Candidate G2R patch; requires independent P3 review.

The decoder never guesses a whitespace bridge without the raw source text. A
bridge is permitted only for consecutive I-X continuation when the intervening
raw characters are nonempty and all Unicode whitespace. Special/pad/O/B and
nonzero-width -100 boundaries always break. Zero-width masked tokens may be
bridged only across proven source-text whitespace, never across U+0008/U+200D.
"""
from typing import Sequence
from .offset_contract import validate_offsets


def decode_bio_spans(offsets: Sequence[Sequence[int]], tags: Sequence[object],
                     attention: Sequence[int], specials: Sequence[int], id2label=None,
                     source_text=None, require_source_text=False):
    """Return (start,end,label), zero-based/end-exclusive in raw Python text.

    This is a *candidate* alignment fix, not CRF decoding or an approval to run
    E0. The byte-identical raw sentence must be passed by G2 and E0 inference.
    """
    if not (len(offsets) == len(tags) == len(attention) == len(specials)):
        raise ValueError('BIO, offsets, attention and specials length mismatch')
    if require_source_text and source_text is None:
        raise RuntimeError('Missing raw source_text for exact BIO offset decoding; fail loud')
    if source_text is not None and not isinstance(source_text, str):
        raise TypeError('source_text must be the unmodified raw Unicode sentence')
    validate_offsets(offsets, source_text)
    spans = []
    active = None
    masked_zero_width = False

    def flush():
        nonlocal active, masked_zero_width
        if active is not None:
            spans.append(tuple(active))
        active = None
        masked_zero_width = False

    for (start, end), raw_tag, att, special in zip(offsets, tags, attention, specials):
        start, end = int(start), int(end)
        tag = id2label.get(raw_tag, raw_tag) if id2label is not None else raw_tag
        if start < 0 or end < 0 or (source_text is not None and end > len(source_text)):
            raise ValueError('Token offset outside raw Unicode source text')
        # Even if BIO says I-X, an explicit special/pad, O or B must not bridge.
        if not att or special:
            flush()
            continue
        if end <= start:
            # Only an unlabelled, non-special, zero-width token can be a
            # candidate for whitespace bridging. Do NOT infer it is whitespace.
            if raw_tag == -100 and active is not None:
                masked_zero_width = True
            else:
                flush()
            continue
        if tag in (-100, 0, 'O'):
            flush()
            continue
        if not isinstance(tag, str) or '-' not in tag:
            flush()
            continue
        prefix, label = tag.split('-', 1)
        if prefix not in ('B','I') or not label:
            flush()
            continue
        if prefix == 'B' or active is None or active[2] != label:
            flush()
            active = [start, end, label]
            continue

        # The tag is I with the same active label. A gap can only be joined
        # using observed whitespace in the raw source, never guessed offsets.
        # Exact adjacency is safe even after an intervening masked zero-width
        # token: no *raw source characters* have been skipped. Candidate A
        # incorrectly split this case and generated artificial false negatives.
        if start == active[1]:
            active[1] = end
        elif active[0] <= start < active[1]:
            # P2-RB-EXEC-IOVERLAP-20261124-A: same-label I in one window; retain maximum end.
            active[1] = max(active[1], end)
        elif (source_text is not None and start > active[1]
              and source_text[active[1]:start].isspace()):
            active[1] = end
        else:
            if source_text is None and start > active[1]:
                raise RuntimeError('Missing raw source_text for non-contiguous I-X; cannot guess bridge')
            flush()
            active = [start, end, label]  # orphan I starts a new exact span
        masked_zero_width = False
    flush()
    return spans
