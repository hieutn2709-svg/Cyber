"""Post hoc diagnostics for a fixed pilot. Never rewrite labels or create a test split."""
import argparse
import csv
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys

from overlap_screen import rows, key, containment, matched, FROZEN, TRACE

ORIGINAL = "bcbbacbd191eb4afadfa74164453aa74f320ce4cbae8b12a02303daf8ef3b93e"
EVAL = "b7d164107b2f997772dcdf236a4a7d8182244b5842bfe1a234a062a7cee1a4a6"


def check(ok, tag):
    if not ok:
        raise ValueError(tag)


def spans(rec, k="entities"):
    return set(map(tuple, rec[k]))


def contained(s, intervals):
    return any(x <= s[0] and s[1] <= y for x,y in intervals)


def compare(mention, candidates):
    if mention in candidates:
        return "same_span_type"
    a,b,t = mention
    if any((a,b)==v[:2] for v in candidates):
        return "same_span_other_type"
    if any(s<b and a<e for s,e,_ in candidates):
        return "partial_overlap"
    return "no_overlap"


def annotation_audit(pairs):
    # One projected annotation set per exact occurrence; deduplicate nested matches
    # in the dev coordinate system. Never use a source key as a report identity.
    intervals, projected, gold = defaultdict(list), defaultdict(set), {}
    boundary = Counter()
    for train,dev,(start,end) in pairs:
        k = key(dev)
        check(train["text"]==dev["text"][start:end],"bad substring")
        intervals[k].append((start,end))
        gold[k] = spans(dev)
        projected[k].update((a+start,b+start,t) for a,b,t in train["entities"])
    out = {}
    for direction in ("dev_to_train","train_to_dev"):
        counts = Counter()
        cross = Counter()
        for k in intervals:
            inner = {m for m in gold[k] if contained(m,intervals[k])}
            refs,target = (inner,projected[k]) if direction=="dev_to_train" else (projected[k],inner)
            for v in refs:
                category = compare(v,target)
                counts[category] += 1
                if category=="same_span_other_type":
                    for s,e,t in target:
                        if (s,e)==v[:2]:
                            cross[v[2]+" -> "+t]+=1
            if direction=="dev_to_train":
                boundary["dev_crosses_matched_boundary"] += sum(any(a<m[1] and b>m[0] for a,b in intervals[k])
                                                            for m in gold[k]-inner)
        out[direction]=dict(denominator=sum(counts.values()),types=dict(sorted(counts.items())),
                            exact_boundary_type_disagreements=dict(sorted(cross.items())))
    check(out["dev_to_train"]["types"]["same_span_type"]==out["train_to_dev"]["types"]["same_span_type"],
          "asymmetric intersection")
    return dict(rows=len(intervals),occurrences=len(pairs),**boundary,**out),intervals,projected


def compact(metric):
    return {f:metric[f] for f in ("tp","fp","fn","P","R","micro_F1","macro_F1")}


def main(kit,archive,dest):
    check(hashlib.sha256((kit/"evaluator/tier2_eval_independent.py").read_bytes()).hexdigest()==EVAL,
          "evaluator hash")
    sys.path.insert(0,str(kit/"evaluator"))
    from tier2_eval_independent import score
    train,dev=[rows(kit/"data"/(k+".jsonl"),FROZEN[k]) for k in ("train","dev")]
    baseline = rows(archive/"export/DEV_PREDICTIONS.jsonl",ORIGINAL)
    window = rows(archive/"trace.jsonl",TRACE)
    manifest = {v["path"]:v["sha256"] for v in csv.DictReader((archive/"export/MANIFEST_SHA256.csv").open())}
    check(manifest["DEV_PREDICTIONS.jsonl"]==ORIGINAL, "manifest")
    prior = json.loads((Path(__file__).resolve().parents[1]/"reports/2026-12-13/window_audit.json").read_text())
    ident = json.loads((archive/"export/RUN_IDENTITY.json").read_text())
    check(ident["run_id"]==prior["run_id"] and prior["trace_sha256"]==TRACE, "pilot ID")
    docs, changed, long_rows = {}, set(), set()
    for row,orig,win in zip(dev,baseline,window,strict=True):
        k=key(row)
        check(k==orig["doc_id"]==win["doc_id"] and row["entities"]==orig["entities"] and k not in docs,
              "row parity")
        docs[k]=(spans(row),spans(orig,"predictions"),spans(win,"predictions"))
        if docs[k][1]!=docs[k][2]:
            changed.add(k)
        if len(win["windows"])>1:
            long_rows.add(k)
    check(len(docs)==1385 and len(long_rows)==20 and len(changed)==19,"row counts")
    totals = []

    def report(label,chosen,span_filter=None):
        selected=[]
        for k in sorted(chosen):
            triple=docs[k]
            if span_filter is not None:
                triple=tuple({m for m in ss if span_filter(k,m)} for ss in triple)
            selected.append((k,*triple))
        a,b=[compact(score((d[0],d[1],d[i]) for d in selected)) for i in (2,3)]
        totals.append(dict(group=label, rows=len(selected),long_rows=len(long_rows & chosen),
            changed_rows=sum(u!=v for _,g,u,v in selected),gold=a["tp"]+a["fn"],
            **{"prefix_"+k:x for k,x in a.items()},**{"window_"+k:x for k,x in b.items()},
            F1_diff_pp=round(b["micro_F1"]-a["micro_F1"],2)))
        return a,b

    all_ids=set(docs)
    a,b=report("all",all_ids)
    check(a==compact(prior["original"]) and b==compact(prior["window"]),"mismatched pilot metrics")
    audit=dict(scope="POST_HOC_DEV_ONLY",run_id=ident["run_id"],prefix_sha256=ORIGINAL,
               window_sha256=TRACE,records=len(docs),annotation={},projection_diagnostic={})
    for threshold in (80,160):
        pairs=list(containment(train,dev,threshold))
        ann, intervals, projected=annotation_audit(pairs)
        audit["annotation"][str(threshold)] = dict(all_sources=ann,by_training_source={
            src:annotation_audit([p for p in pairs if p[0]["source"]==src])[0]
            for src in sorted({p[0]["source"] for p in pairs})})
        hit=set(intervals)
        reverse={key(x) for x,_,_ in containment(dev,train,threshold)}
        report(f"drop_rows_containing_train_{threshold}",all_ids-hit)
        report(f"only_rows_containing_train_{threshold}",hit)
        report(f"drop_rows_both_directions_{threshold}",all_ids-hit-reverse)
        inside = lambda k,m: contained(m,intervals.get(k,()))
        report(f"inside_match_{threshold}",all_ids,inside)
        report(f"outside_match_{threshold}",all_ids,lambda k,m:not inside(k,m))
        report(f"long_outside_match_{threshold}",long_rows,lambda k,m:not inside(k,m))
        # Copying training labels would be invalid as a model benchmark.
        # This is a label agreement diagnostic only.
        counts = defaultdict(Counter)
        for k in sorted(hit):
            g,p,q=docs[k]
            for m in g:
                if not inside(k,m):
                    continue
                v = counts[compare(m,projected[k])]
                v.update(gold=1,prefix_tp=m in p,window_tp=m in q)
            for name,pred in (("prefix",p),("window",q)):
                for m in pred-g:
                    if inside(k,m):
                        counts["false_positives"][name+"_fp"]+=1
                        counts["false_positives"][name+"_matching_train"]+=int(m in projected[k])
        audit["projection_diagnostic"][str(threshold)] = dict(sorted(counts.items()))
    for n in (10,20,40):
        shared=matched(train,dev,n)
        flagged={k for k,v in shared.items() if v}
        report(f"drop_rows_shared_{n}_words",all_ids-flagged)
        report(f"outside_{n}_words",all_ids,lambda k,m:not contained(m,shared[k]))
    # Leave-one-long-row-out influence, not a confidence interval over reports.
    for k in sorted(long_rows):
        report("omit_"+k,all_ids-{k})
    with (dest/"sensitivity.csv").open("x",newline="") as f:
        w=csv.DictWriter(f,fieldnames=totals[0].keys(),lineterminator="\n")
        w.writeheader()
        w.writerows(totals)
    with (dest/"label_agreement.json").open("x") as f:
        json.dump(audit,f,indent=2,sort_keys=True)
        f.write("\n")
    print("PAIRED_SENSITIVITY_COMPLETE",len(totals),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ("archive","kit","out"):
        parser.add_argument("--"+k,required=True,type=Path)
    a=parser.parse_args()
    main(a.kit,a.archive,a.out)
