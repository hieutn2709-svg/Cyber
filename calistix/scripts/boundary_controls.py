"""Counterfactual boundary conventions and label-free checks. No fitting or gold edits."""
from collections import Counter
from pathlib import Path
import argparse
import hashlib

from reconcile_backup import (HERE, verify, read, records, encode, projection, align, DECODERS,
                              require, table, write, prove_dual, RAW, TRIM)
from overlap_screen import FROZEN, rows, key
from screen_reports import COMMIT


def shifted(ref, windows, offsets):
    # Use the same full-text mapping for repeated tokens at window edges.
    out = []
    for i, w in enumerate(windows):
        a = 1 + i * 382
        b = a + len(w["input_ids"]) - 2
        require(w["input_ids"][1:-1] == ref["input_ids"][a:b], "window identity")
        out.append(dict(w, offset_mapping=[(0,0), *offsets[a:b], (0,0)]))
    return out


def counterfactual(tok, fp, labels):
    # The two conventions give different targets for precisely the same input.
    tally = Counter()
    for n in (0, 380, 381, 382, 508, 509, 510, 890):
        for name in ("Alpha", "Beta Labs", "Vega", "North Bank"):
            for side, marker in (("left", "\x08"), ("right", "\u200d")):
                full = marker + name if side == "left" else name + marker
                start = len("one " * n)
                text = "one " * n + full + " next" * 15
                ref, ws = encode(tok, text, 512, False, fp)
                raw = ref["offset_mapping"]
                off = projection(text, raw)
                require(sum(x!=y for x,y in zip(raw,off,strict=True))==1,"unexpected projection")
                prove_dual(text, ws, ref, RAW, 512, 128)
                tally["texts"] += 1
                tally["multiple_windows"] += int(len(ws) > 1)
                for kind, tag in (("include", full), ("exclude", name)):
                    a = text.index(tag, start)
                    for policy, view in (("native",ws),("project",shifted(ref,ws,off))):
                        _, ledger, clashes = align.assign_labels(view, [(a,a+len(tag),"identity")], labels,
                            source_text=text, decoder=DECODERS["bert"].decode_bio_spans)
                        require(not clashes,"control collision")
                        tally[kind+"_"+policy+"_pass"] += int(ledger[0]["roundtrip_pass"])
    return dict(tally)


def main(archive, kit, outside, out):
    report = HERE/"reports/2026-12-16"
    pin = read(report/"external_inputs.json")
    require(pin["commit"]==COMMIT and len(pin["sources"])==34, "manifest")
    dataset = {s:rows(kit/"data"/(s+".jsonl"),h) for s,h in FROZEN.items()}
    labels = {t:i for i,t in enumerate(["O"]+[p+l for l in read(kit/"configs/labels.json")
                                        for p in ("B-","I-")])}
    bt,bfp,_ = verify(archive, "bert")
    st,sfp,_ = verify(archive, "securebert")
    stats = dict(control=counterfactual(bt,bfp,labels),scope="POST_HOC_BOUNDARY_AUDIT",
                 annotations_accessed_external=False,official_E0=False)
    data = []
    for i, src in enumerate(pin["sources"],1):
        path = Path(src["path"])
        require(path.parent==Path("AnnoCTR/text/test") and path.suffix==".txt","text only")
        b = (outside/path).read_bytes()
        require(hashlib.sha1(f"blob {len(b)}\0".encode()+b).hexdigest()==src["sha"],"pin mismatch")
        s = b.decode("utf-8")
        br,bw = encode(bt,s,512,False,bfp)
        sr,sw = encode(st,s,512,True,sfp)
        prove_dual(s,bw,br,RAW,512,128)
        prove_dual(s,sw,sr,TRIM,512,128)
        raw = br["offset_mapping"]
        space = lambda w: sum(s[a:z].isspace() for a,z in w["offset_mapping"])
        data.append(dict(report=f"A{i:02}",backspaces=s.count("\x08"),joiners=s.count("\u200d"),
                     bert_changes=sum(a!=z for a,z in zip(raw,projection(s,raw),strict=True)),
                     bert_windows=len(bw),securebert_windows=len(sw),
                     pure_space_ordinals=space(sr),pure_space_window_tokens=sum(map(space,sw))))
    stats["outside"] = {k:sum(t[k] for t in data) for k in data[0] if k!="report"}
    stats["outside"]["reports_with_spaces"] = sum(bool(v["pure_space_ordinals"]) for v in data)
    stats["outside"]["reports"] = len(data)
    tally = Counter()
    deltas = []
    for split, records_ in dataset.items():
        for row in records_:
            s = row["text"]
            if "\x08" not in s and "\u200d" not in s:
                continue
            ref, ws = encode(bt,s,512,False,bfp)
            raw = ref["offset_mapping"]
            off = projection(s,raw)
            for j,(old,new) in enumerate(zip(raw,off,strict=True)):
                if old == new:
                    continue
                added=set(range(*new))-set(range(*old))
                exact=[t for a,z,t in row["entities"] if added & set(range(a,z))]
                touched=[t for a,z,t in row["entities"] if new[0]<z and new[1]>a]
                tally["added_inside" if exact else "added_outside"] += 1
                tally["outside_adjacent_gold"] += int(bool(touched) and not exact)
                deltas.append(dict(split=split,key=key(row),token_ordinal=j-1,old_start=old[0],
                     old_end=old[1],new_start=new[0],new_end=new[1],added_inside=";".join(exact) or "none",
                     token_touches=";".join(touched) or "none"))
    require(len(deltas)==19,"different BERT change count")
    stats["observed"] = dict(tally)
    idx = {(s,key(r)):r["text"] for s,ds in dataset.items() for r in ds}
    cases = list(records(report/"historical_failures.csv"))
    duplicates=[]
    for i,t in enumerate(cases,1):
        if t["encoder"]!="bert":
            continue
        for j,u in enumerate(cases,1):
            if u["encoder"]!="bert" or u["split"]!="train":
                continue
            a,b = idx["train",u["sentence_key"]],idx[t["split"],t["sentence_key"]]
            d = int(t["start"])-int(u["start"])
            if len(a)<len(b) and d>=0 and b[d:d+len(a)]==a and d+int(u["end"])==int(t["end"]):
                duplicates.append([f"H{j:03}",f"H{i:03}",t["split"]])
    stats["bert_exact_train_row_inside_target_at_same_span"] = duplicates
    out.mkdir(exist_ok=False,parents=True)
    table(out/"external_controls.csv",data)
    table(out/"bert_changes.csv",deltas)
    write(out/"controls.json",stats)
    print(stats)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("archive","kit","outside","out"):
        p.add_argument("--"+name,required=True,type=Path)
    main(**vars(p.parse_args()))
