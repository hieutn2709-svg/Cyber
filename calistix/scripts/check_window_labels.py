"""G2 research check: exact multiset across windows, owners and fragment masks.
This is deterministic label reconstruction, not prediction or G3 approval.
"""
import argparse
from collections import Counter
from pathlib import Path
from reconcile_backup import (verify, encode, align, DECODERS, require, read, table,
                              write, sha, lines, FILES, projection, prove_dual, RAW, TRIM)
from boundary_controls import shifted


def variants(name,text,ref,ws):
    yield "candidate",ws
    if name=="bert":
        off=projection(text,ref["offset_mapping"])
        yield "shadow_extension",shifted(ref,ws,off) if off!=ref["offset_mapping"] else ws
    if name=="securebert":
        yield "mask_space",[dict(w,offset_mapping=[(b,b) if text[a:b].isspace() else (a,b)
                       for a,b in w["offset_mapping"]]) for w in ws]


def assess(name,row,windows,bio,stats):
    text=row["text"]
    decoder=DECODERS[name].decode_bio_spans
    mapping={i:s for s,i in bio.items()}
    items,entries,clashes=align.assign_labels(windows,row["entities"],bio,source_text=text,decoder=decoder)
    gold=Counter(map(tuple,row["entities"]))
    pred=Counter()
    expected=[{} for _ in windows]
    stats.update(rows=1,windows=len(windows),multi_window_rows=int(len(windows)>1),
                 mentions=sum(gold.values()),collisions=len(clashes))
    for entry in entries:
        # Derive each owner from token geometry without using the aligner's own hit list.
        a,z,l=entry["start"],entry["end"],entry["label"]
        overlaps=[]
        exact=[]
        for wi,w in enumerate(windows):
            spans=w["offset_mapping"]
            js=[j for j,(s,e) in enumerate(spans) if w["attention_mask"][j] and
                not w["special_tokens_mask"][j] and e>s and s<z and a<e]
            if js:
                overlaps.append((wi,js))
                if min(spans[j][0] for j in js)==a and max(spans[j][1] for j in js)==z:
                    exact.append(wi)
        first=min(exact,default=None)
        stats["wrong_owner"]+=int(first!=entry["owner_window"])
        stats["without_exact_window"]+=int(first is None)
        stats["multiple_exact_windows"]+=int(len(exact)>1)
        for wi,js in overlaps:
            for n,j in enumerate(js):
                if wi!=first:
                    stats["other_hits"]+=1
                    stats["unmasked_other_hits"]+=int(items[wi]["labels"][j]!=-100)
                expected[wi][j]=bio[("B-" if n==0 else "I-")+l] if wi==first else -100
    for wi,w in enumerate(items):
        for j,(s,e) in enumerate(w["offset_mapping"]):
            disabled=not w["attention_mask"][j] or w["special_tokens_mask"][j] or s==e
            tag=expected[wi].get(j,-100 if disabled else bio["O"])
            stats["bio_mismatches"]+=int(w["labels"][j]!=tag)
            stats["supervised_tokens"]+=int(w["labels"][j]!=-100)
        pred.update(decoder(w["offset_mapping"],w["labels"],w["attention_mask"],w["special_tokens_mask"],
                    id2label=mapping,source_text=text,require_source_text=True))
    stats["missing"]+=sum((gold-pred).values())
    stats["extra_including_duplicates"]+=sum((pred-gold).values())
    stats["repeated_outputs"]+=sum(v-1 for v in pred.values())
    stats["exact_rows"]+=int(pred==gold)
    return items


def main(kit,archive,out):
    require(all(sha(kit/p)==h for p,h in FILES.items()),"wrong inputs")
    labels=read(kit/"configs/labels.json")
    seq=["O"]+[p+l for l in labels for p in ("B-","I-")]
    bio={t:i for i,t in enumerate(seq)}
    data=[]
    delta=Counter()
    for name in ("roberta","bert","securebert"):
        tok,fp,_=verify(archive,name)
        for split in ("train","dev"):
            stats={}
            for row in lines(kit/"data"/(split+".jsonl")):
                text=row["text"]
                ref,ws=encode(tok,text,512,name=="securebert",fp)
                if len(ws)>1:
                    prove_dual(text,ws,ref,TRIM if name=="securebert" else RAW,512,128)
                for v,view in variants(name,text,ref,ws):
                    counts=stats.setdefault(v,Counter())
                    before=assess(name,row,view,bio,counts)
                    if v=="candidate":
                        primary=before
                    else:
                        def tag(x):
                            return "MASK" if x==-100 else seq[x].split("-")[0]
                        for x,y in zip(primary,before,strict=True):
                            for a,b in zip(x["labels"],y["labels"],strict=True):
                                if a!=b:
                                    delta[name,split,tag(a),tag(b)]+=1
            for v,c in stats.items():
                require(c["mentions"]==({"train":28912,"dev":5359}[split]),"missing mentions")
                data.append(dict(encoder=name,split=split,variant=v,**c))
                print(name,split,v,c["mentions"],c["missing"],c["extra_including_duplicates"],flush=True)
    out.mkdir(exist_ok=False,parents=True)
    table(out/"g2_counts.csv",data)
    table(out/"g2_mask_delta.csv",[dict(encoder=n,split=s,candidate=x,alternative=y,positions=v)
                                   for (n,s,x,y),v in sorted(delta.items())])
    write(out/"g2_context.json",dict(kind="GOLD_BIO_MULTIPLICITY_AUDIT",source=sha(Path(__file__)),
          inputs=FILES,length=512,overlap=128,models_loaded=False,prediction_scores=False,
          training_authorized=False,release_accepted=False))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("kit","archive","out"):
        p.add_argument("--"+k,type=Path,required=True)
    main(**vars(p.parse_args()))
