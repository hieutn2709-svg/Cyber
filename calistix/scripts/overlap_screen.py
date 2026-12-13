"""Check literal train/dev containment and shared word runs without modifying gold.

A screening diagnostic, not a claim of document-level independence or a new split.
The input to the optional paired audit is private and stays outside Git.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re

FROZEN = {"train":"ba267cd227359e6803eee523d65de2f97de33b92d1a9067afc4503eb9587c863",
          "dev":"7869c17378f23cc0ebf5ebc2932f414999ec6db8d8f3074a729e15bf9ee29462"}
TRACE = "b1535e38cc7ab1c82bc49d7d5eae0274d4e8eca956d2fe534aaf8bd58b88530a"


def rows(path, checksum):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != checksum:
        raise ValueError(f"Unexpected hash: {path.name}")
    return [json.loads(line) for line in data.decode().splitlines()]


def key(r):
    return r["source"]+":"+str(r["sent_id"])


def containment(patterns, targets, threshold):
    """Complete, case-sensitive text of a shorter row, not just its prefix."""
    index = defaultdict(list)
    for r in patterns:
        p = r["text"]
        if len(p) >= threshold:
            index[p[:threshold]].append(r)
    for target in targets:
        s = target["text"]
        for start in range(len(s)-threshold+1):
            for r in index.get(s[start:start+threshold], ()):
                if len(s)>len(r["text"]) and s.startswith(r["text"],start):
                    yield r, target, (start, start+len(r["text"]))


def shingles(r, size):
    tokens = list(re.finditer(r"\S+", r["text"]))
    parts = [m.group().casefold() for m in tokens]
    for i in range(len(tokens)-size+1):
        yield tuple(parts[i:i+size]), (tokens[i].start(),tokens[i+size-1].end())


def matched(train, dev, size):
    signatures = {k for r in train for k,_ in shingles(r,size)}
    return {key(r):[span for k,span in shingles(r,size) if k in signatures] for r in dev}


def summarize(dev, intervals):
    hits = [r for r in dev if intervals.get(key(r))]
    return {"rows":len(hits), "by_source":dict(Counter(r["source"] for r in hits)),
            "gold_in_rows":sum(len(r["entities"]) for r in hits),
            "gold_inside_single_match":sum(any(a<=s and e<=b for a,b in intervals[key(r)])
                 for r in hits for s,e,_ in r["entities"])}


def paired(dev, shared, old, new):
    if not (len(dev)==len(old)==len(new)==1385):
        raise ValueError("incomplete")
    results = defaultdict(Counter)
    for row, x, y in zip(dev,old,new):
        k = key(row)
        if x["doc_id"]!=k or y["doc_id"]!=k or x["entities"]!=row["entities"]:
            raise ValueError("wrong key or labels")
        long = len(y["windows"])>1
        g, a, b = [set(map(tuple,spans)) for spans in
                   [row["entities"],x["predictions"],y["predictions"]]]
        for ent in g|a|b:
            s,e,_ = ent
            match = any(lo<=s and e<=hi for lo,hi in shared[k])
            group = ("long" if long else "short")+("_shared" if match else "_outside")
            c = results[group]
            c["gold"] += ent in g
            for preds, name in ((a,"orig"),(b,"win")):
                c[name+"_tp"] += ent in g and ent in preds
                c[name+"_fp"] += ent not in g and ent in preds
    for keyname, expected in [("gold",5359),("orig_tp",1737),("orig_fp",1422),
                              ("win_tp",3042),("win_fp",2566)]:
        if sum(c[keyname] for c in results.values()) != expected:
            raise ValueError("count mismatch: "+keyname)
    return results


def audit(root, trace=None):
    train,dev = [rows(root/"data"/(s+".jsonl"),FROZEN[s]) for s in ("train","dev")]
    if trace:
        old = [json.loads(l) for l in (root/"DEV_PREDICTIONS.jsonl").read_text().splitlines()]
        new = rows(trace,TRACE)
    summary = dict(scope="POST_HOC_TRAIN_DEV_TEXT_SCREEN", frozen=FROZEN,
                   exact_full_rows=len({r['text'] for r in train}&{r['text'] for r in dev}),
                   exact_substrings={}, casefold_whitespace_runs={})
    for n in [80,160]:
        spans = defaultdict(list)
        sources = Counter()
        ids = set()
        for a,b,span in containment(train,dev,n):
            spans[key(b)].append(span)
            sources[a["source"]+"->"+b["source"]] += 1
            ids.add(key(a))
        reverse = {key(a) for a,_,_ in containment(dev,train,n)}
        summary["exact_substrings"][n] = dict(
            train_rows_inside_dev=len(ids), occurrences_by_direction=dict(sources),
            dev_rows_inside_train=len(reverse), **summarize(dev,spans))
        if n==80 and trace:
            summary["span_partition_exact80"] = paired(dev,spans,old,new)
            summary["long_rows_with_train_substrings"] = sum(
                len(r["windows"])>1 and bool(spans[r["doc_id"]]) for r in new)
    for n in [10,20,40]:
        shared = matched(train,dev,n)
        summary["casefold_whitespace_runs"][n] = summarize(dev,shared)
        if n==20 and trace:
            summary["span_partition_20"] = paired(dev,shared,old,new)
    return summary


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("extracted_zip",type=Path)
    p.add_argument("--trace",type=Path)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    report=audit(a.extracted_zip,a.trace)
    with a.output.open("x",encoding="utf8") as f:
        json.dump(report,f,indent=2)
    print(json.dumps(report,indent=2))
