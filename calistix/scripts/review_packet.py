"""Prepare an unsigned, private adjudication queue. Do not change corpus labels."""
import csv
from collections import defaultdict, Counter
from pathlib import Path
import argparse
import json
import hashlib
from overlap_screen import containment, key, rows, FROZEN


def save(p, data):
    with p.open("x", encoding="utf-8-sig", newline="") as f:
        w=csv.DictWriter(f,fieldnames=[*data[0],"reader_1","reader_2","decision","rationale"])
        w.writeheader()
        for row in data:
            w.writerow(row)


def review(kit, results, dest):
    dest.mkdir(parents=True, exist_ok=False)
    train,dev=[rows(kit/"data"/(k+".jsonl"),FROZEN[k]) for k in ("train","dev")]
    mapping=defaultdict(set)
    for s,t,(a,b) in containment(train,dev,80):
        for start,end,label in s["entities"]:
            mapping[key(t),a+start,a+end].add((label,key(s),start,end))
    conflicts=[]
    for row in dev:
        for start,end,label in row["entities"]:
            candidates=sorted(mapping.get((key(row),start,end),()))
            if not candidates or any(x[0]==label for x in candidates):
                continue
            conflicts.append(dict(case_id=f"L{len(conflicts)+1:03d}",dev_key=key(row),
                start=start,end=end,dev_label=label,train_labels="; ".join(sorted({x[0] for x in candidates})),
                train_coordinates="; ".join(f"{k} [{a},{b}) {lab}" for lab,k,a,b in candidates),
                surface_sha256=hashlib.sha256(row["text"][start:end].encode()).hexdigest()))
    if len(conflicts)!=287:
        raise ValueError("unexpected conflict count")
    save(dest/"label_conflicts_287.csv",conflicts)
    for name in ("review120","historical_failures"):
        with (results/(name+".csv")).open(encoding="utf8") as f:
            save(dest/(name+"_review.csv"),list(csv.DictReader(f)))
    edges=json.loads((results/"external_pairs.json").read_text())["pairs"]
    with (results/"external_screen.csv").open() as f:
        reports=list(csv.DictReader(f))
    adj={r["report"]:set() for r in reports}
    for edge in edges:
        a,b=edge["report_a"],edge["report_b"]
        adj[a].add(b)
        adj[b].add(a)
    roots={}
    for k in adj:
        todo=[k]
        while todo:
            node=todo.pop()
            if node in roots:
                continue
            roots[node]=k
            todo.extend(adj[node])
    for r in reports:
        k=r["report"]
        r["provisional_group"]=roots[k]
        r["direct_links"]=";".join(sorted(adj[k]))
    save(dest/"external_review_34.csv",reports)
    print("PROVISIONAL_COMPONENTS",len(set(roots.values())),Counter(roots.values()).most_common(3))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("kit","results","dest"):
        p.add_argument("--"+arg,type=Path,required=True)
    a=p.parse_args()
    review(a.kit,a.results,a.dest)
