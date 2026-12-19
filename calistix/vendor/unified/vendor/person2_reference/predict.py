from __future__ import annotations
from collections import defaultdict
from typing import Dict, List, Sequence, Tuple
import torch
from .data import Document
from .windowing import make_document_windows


def _decode_tags(tag_ids, offsets, probs, id2label):
    out, active = [], None
    for tag_id, (start,end), prob in zip(tag_ids, offsets, probs):
        if end <= start:
            continue
        tag = id2label[int(tag_id)]
        if tag == "O":
            if active: out.append(active); active = None
            continue
        if tag.startswith("B-"):
            if active: out.append(active)
            active = {"start": start, "end": end, "label": tag[2:], "_scores": [float(prob)]}
        elif tag.startswith("I-"):
            lab = tag[2:]
            if active and active["label"] == lab and start >= active["end"]:
                active["end"] = max(active["end"], end); active["_scores"].append(float(prob))
            else:
                if active: out.append(active)
                active = {"start": start, "end": end, "label": lab, "_scores": [float(prob)]}
    if active: out.append(active)
    for e in out:
        scores = e.pop("_scores", [])
        e["score"] = sum(scores) / max(1, len(scores))
    return out


def _merge_overlapping_window_spans(candidates: List[dict], text: str) -> List[dict]:
    # Deduplicate exact predictions, keeping the higher-confidence instance.
    exact = {}
    for c in candidates:
        key = (int(c["start"]), int(c["end"]), str(c["label"]))
        if key not in exact or float(c.get("score",0)) > float(exact[key].get("score",0)):
            exact[key] = dict(c)
    rows = sorted(exact.values(), key=lambda x: (x["start"], x["end"], x["label"]))
    # Merge only strongly overlapping same-label fragments touching chunk boundaries.
    changed = True
    while changed:
        changed = False
        for i in range(len(rows)):
            if changed: break
            for j in range(i+1, len(rows)):
                a,b = rows[i],rows[j]
                if a["label"] != b["label"]: continue
                inter = max(0, min(a["end"],b["end"])-max(a["start"],b["start"]))
                min_len = max(1,min(a["end"]-a["start"],b["end"]-b["start"]))
                edge = any([a.get("touches_left"),a.get("touches_right"),b.get("touches_left"),b.get("touches_right")])
                if inter/min_len >= 0.50 and edge:
                    a["start"] = min(a["start"],b["start"]); a["end"] = max(a["end"],b["end"])
                    a["score"] = max(float(a.get("score",0)),float(b.get("score",0)))
                    a["text"] = text[a["start"]:a["end"]]
                    rows.pop(j); changed = True; break
    clean=[]
    for e in rows:
        s,eend = int(e["start"]),int(e["end"])
        if not (0 <= s < eend <= len(text)): continue
        clean.append({"start":s,"end":eend,"label":str(e["label"]),"text":text[s:eend],"score":float(e.get("score",0))})
    return clean


@torch.no_grad()
def predict_documents(model, tokenizer, docs: Sequence[Document], labels: List[str], max_length=256, overlap_tokens=64, batch_size=8, device=None, confidence_threshold=0.0, window_strategy="sliding"):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device); model.eval()
    label2id = {lab:i for i,lab in enumerate(labels)}
    o_id = label2id["O"]
    id2label = {i:lab for i,lab in enumerate(labels)}
    all_windows=[]; docs_by_id={d.doc_id:d for d in docs}
    for doc in docs:
        for w in make_document_windows(doc, tokenizer, label2id, max_length, overlap_tokens, use_gold_boundaries=False, window_strategy=window_strategy):
            all_windows.append((doc,w))
    candidates = defaultdict(list)
    for bstart in range(0,len(all_windows),batch_size):
        batch = all_windows[bstart:bstart+batch_size]
        max_len=max(len(w.input_ids) for _,w in batch)
        pad_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
        ids=torch.full((len(batch),max_len),pad_id,dtype=torch.long,device=device)
        att=torch.zeros((len(batch),max_len),dtype=torch.long,device=device)
        for i,(_,w) in enumerate(batch):
            ids[i,:len(w.input_ids)] = torch.tensor(w.input_ids,device=device)
            att[i,:len(w.attention_mask)] = torch.tensor(w.attention_mask,device=device)
        emissions=model(input_ids=ids,attention_mask=att)
        probs=torch.softmax(emissions,dim=-1)
        if model.mode=="crf":
            paths=model.crf.decode(emissions,att.bool())
        else:
            paths=emissions.argmax(-1).detach().cpu().tolist()
        probs=probs.detach().cpu()
        for i,(doc,w) in enumerate(batch):
            plen=len(w.input_ids)
            path=paths[i][:plen]
            # Per-token confidence for the predicted class; special tokens are ignored below.
            path_tensor = torch.tensor(path, dtype=torch.long)
            p=probs[i, torch.arange(plen), path_tensor].tolist()
            spans=_decode_tags(path,w.offsets,p,id2label)
            content_offsets=[(s,e) for s,e in w.offsets if e>s]
            chunk_start=min((s for s,e in content_offsets),default=0)
            chunk_end=max((e for s,e in content_offsets),default=0)
            for sp in spans:
                sp["touches_left"] = sp["start"] <= chunk_start + 1
                sp["touches_right"] = sp["end"] >= chunk_end - 1
                sp["window_index"] = w.window_index
                candidates[doc.doc_id].append(sp)
    results={}
    for doc in docs:
        merged = _merge_overlapping_window_spans(candidates[doc.doc_id],doc.text)
        results[doc.doc_id] = [e for e in merged if float(e.get("score", 0.0)) >= confidence_threshold]
    return results
