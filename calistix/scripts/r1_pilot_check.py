"""Post-pilot diagnostic on pinned original predictions; no fitting or re-split."""
from collections import Counter, defaultdict
from pathlib import Path
import argparse
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"p2_rebuilt/scripts"))
from common import KIT, ARCHIVE, ROOT, LABELS, check, sha, table, read, save, validate_inputs
from paired_sensitivity import ORIGINAL, EVAL, spans
from overlap_screen import FROZEN, TRACE, key, rows, containment


def main(out):
    validate_inputs()
    from tier2_eval_independent import score
    gold = read(KIT/"configs/labels.json")
    ds = {s:rows(KIT/"data"/(s+".jsonl"),FROZEN[s]) for s in ("train","dev")}
    baseline = rows(ARCHIVE/"export/DEV_PREDICTIONS.jsonl", ORIGINAL)
    window = rows(ARCHIVE/"trace.jsonl",TRACE)
    prior = read(ROOT/"calistix/reports/2026-12-13/window_audit.json")
    check(read(ARCHIVE/"export/RUN_IDENTITY.json")["run_id"]==prior["run_id"]
        and prior["trace_sha256"]==TRACE, "wrong pilot")
    ids, intervals = set(), defaultdict(list)
    for a,b,bounds in containment(ds["train"],ds["dev"],80):
        ids.add(key(a))
        intervals[key(b)].append(bounds)
    by_source = defaultdict(list)
    docs = {}
    for r,p,w in zip(ds["dev"],baseline,window,strict=True):
        k = key(r)
        check(k==p["doc_id"]==w["doc_id"] and r["entities"]==p["entities"] and k not in docs, k)
        docs[k] = (spans(r),spans(p,"predictions"),spans(w,"predictions"))
        by_source[r["source"]].append(k)
    check(len(docs)==1385 and len(intervals)==30 and len(ids)==767,"screen")
    all_keys = set(docs)
    slices = {"all":all_keys, "flagged80":set(intervals), "other80":all_keys-set(intervals)}
    for source, keys in sorted(by_source.items()):
        slices[source] = set(keys)
        slices[source+"_other80"] = set(keys)-set(intervals)
    summaries, details, counts = [], [], []
    for label in LABELS+sorted(set(gold)-set(LABELS)):
        c = Counter()
        for split,data in ds.items():
            for r in data:
                hits = [(a,b) for a,b,t in r["entities"] if t==label]
                c[split] += len(hits)
                c[split+"_rows"] += bool(hits)
                if split=="dev":
                    c[r["source"]] += len(hits)
                    c["inside80"] += sum(any(lo<=a and b<=hi for lo,hi in intervals.get(key(r),()))
                                         for a,b in hits)
        counts.append(dict(label=label,focus=int(label in LABELS),**c))
    for group,keys in slices.items():
        for scope,types in [("all21",set(gold)),("focus8",set(LABELS)),("other13",set(gold)-set(LABELS))]:
            def filtered(k, i):
                return {m for m in docs[k][i] if m[2] in types}
            results = []
            for i,method in enumerate(("prefix","window"),1):
                calc = score((k,filtered(k,0),filtered(k,i)) for k in sorted(keys))
                if (group,scope)==("all","all21"):
                    expected = prior["original" if i==1 else "window"]
                    check(all(calc[m]==expected[m] for m in ("tp","fp","fn","micro_F1","macro_F1")),
                          "pilot mismatch")
                results.append(calc)
                if scope=="all21":
                    for t in sorted(types):
                        v = calc["per_label"].get(t,dict(tp=0,fp=0,fn=0,support=0,P=None,R=None,F1=None))
                        details.append(dict(group=group,method=method,label=t,focus=int(t in LABELS),
                            **{h:v[h] for h in ("tp","fp","fn","support","P","R","F1")}))
            a,b = results
            diff = sum(filtered(k,1)!=filtered(k,2) for k in keys)
            summaries.append(dict(group=group,scope=scope,rows=len(keys),changed_rows=diff,
                gold=a["tp"]+a["fn"],**{prefix+"_"+m:v[m] for prefix,v in zip(("prefix","window"),results)
                for m in ("tp","fp","fn","P","R","micro_F1","macro_F1")},
                delta_pp=round(b["micro_F1"]-a["micro_F1"],2)))
    for i in range(0,len(summaries),3):
        for metric in ("gold",*[s+"_"+m for s in ("prefix","window") for m in ("tp","fp","fn")]):
            check(summaries[i][metric]==sum(a[metric] for a in summaries[i+1:i+3]),"partition")
    out.mkdir(parents=True,exist_ok=False)
    table(out/"pilot_slices.csv",summaries)
    table(out/"pilot_per_label.csv",details)
    table(out/"label_support.csv",counts)
    save(out/"pilot_scope.json",dict(run_id=prior["run_id"],scope="POST_HOC_DEV_DIAGNOSTIC_ONLY",
         train_records_matched=len(ids),dev_records_marked=len(intervals),original_sha256=ORIGINAL,
         window_sha256=TRACE,evaluator_sha256=EVAL,inputs=FROZEN,focus=LABELS,
         rule="Flag whole dev rows strictly containing an entire verbatim train row of >=80 characters. "
              "Case sensitive. other80 is the complement, not a holdout. Filter Gold and predictions "
              "by label set before scoring; deltas use displayed rounded scores. No re-training."))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out",required=True,type=Path)
    main(parser.parse_args().out)
