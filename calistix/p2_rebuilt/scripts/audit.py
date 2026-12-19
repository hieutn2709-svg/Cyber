"""CPU diagnostics are segregated. Formal evidence requires prior G0 on R1."""
from collections import Counter, defaultdict
import argparse
import json
from common import (ARCHIVE, SAMPLE, WORK, RESULTS, MODELS, SPECS, POLICY, check, save, table,
                    contents, receipt, now)
from corpus import Pipeline, dataset, align, key
from reconcile_backup import records, check_gold, LENGTHS
from check_window_labels import assess

GROUPS = {"summary":"g1_coverage_summary.csv", "label":"g1_per_label.csv",
          "length":"g1_per_length.csv","feature":"g1_per_feature.csv"}
G1_FILES = [*GROUPS.values(),"tokenizer_manifest.json","G1_REPORT.md"]
G2_FILES = ["g2_token_tag_trace.jsonl","g2_full_gold_representability.csv"]
ERRORS = ("collisions","bio_mismatches","missing","extra_including_duplicates",
          "repeated_outputs","wrong_owner","without_exact_window","unmasked_other_hits")


def coverage(p, rows, features, totals):
    for limit in LENGTHS[p.name]:
        for i,row in enumerate(rows):
            _, ws, _, _ = p.windows(row["text"], limit)
            for j,(a,b,label) in enumerate(row["entities"]):
                s = align.analyze_entity(ws,a,b)
                groups = [("summary","all"),("label",label),
                          ("length","<10" if b-a<10 else "10-39" if b-a<40 else "40+")]
                groups.extend(("feature",f) for f in features[i,j])
                for group,stratum in groups:
                    totals[p.name,limit,group,stratum].update(
                        gold_mentions=1, prefix_full=int(s["states"][0]["status"]=="FULL"),
                        sliding_full=int(bool(s["full_window_ids"])),
                        sliding_full_exact=int(bool(s["exact_window_ids"])))
        c = totals[p.name,limit,"summary","all"]
        check(c["gold_mentions"] == c["sliding_full_exact"] == 5359, (p.name,limit,c))
        print("coverage",p.name,limit,dict(c),flush=True)


def g1(d, identity):
    d.mkdir(parents=True)
    rows, features = dataset("dev"), {}
    for v in records(ARCHIVE/"g1/g1_coverage_detail.csv"):
        if v["encoder"] == "roberta" and v["max_length"] == "512":
            i = int(v["row_index"])
            j = check_gold(v,rows[i],"")
            features[i,j] = v["features"].split(",")
    check(len(features)==5359, "feature reference")
    totals, tokens = defaultdict(Counter), []
    for name in MODELS:
        p = Pipeline(name)
        coverage(p, rows, features, totals)
        tokens.append(dict(**SPECS[name], policy=p.policy, fingerprint=p.fp))
    for group,f in GROUPS.items():
        table(d/f, [dict(encoder=n,max_length=l,stratum=s,**c)
                    for (n,l,g,s),c in sorted(totals.items()) if g==group])
    save(d/"tokenizer_manifest.json",tokens)
    (d/"G1_REPORT.md").write_text("# P2-R1\n\n"+identity["mode"]+
        ": dev only. Sliding coverage by absolute token position. Feature strata from verified archive. "
        "See g1_coverage_summary.csv. No prediction metrics.\n", encoding="utf8")
    save(d/"G1_status.json",dict(**identity,phase="G1",status="PASS",created=now(),
         files=receipt(d,G1_FILES),gold_per_setting=5359,settings=7))


def panel():
    return {(v["sentence_key"],int(v["start"]),int(v["end"]),v["label"]):int(v["sample_id"])
            for v in records(SAMPLE)}


def g2(name, d, identity):
    d.mkdir(parents=True)
    sample, p, traces, scores = panel(), Pipeline(name), {}, []
    check(len(sample)==120, "panel size")
    for split in ("train","dev"):
        stats = Counter()
        for r in dataset(split):
            _,ws,_,_ = p.windows(r["text"])
            items = assess(name,r,ws,p.bio,stats)
            for a,b,l in r["entities"]:
                idx = sample.get((key(r),a,b,l))
                if idx is None:
                    continue
                s = align.analyze_entity(ws,a,b)
                check(idx not in traces and s["owner_window"] is not None,"panel identity")
                windows = []
                for w,st in zip(items,s["states"],strict=True):
                    if not st["hits"]:
                        continue
                    windows.append(dict(window=w["window_id"],state=st["status"],
                        tokens=[[j,w["input_ids"][j],*w["raw_offset_mapping"][j],
                                 *w["offset_mapping"][j],w["labels"][j]] for j in st["hits"]]))
                traces[idx] = dict(sample_id=idx,key=key(r),split=split,gold=[a,b,l],
                                   owner=s["owner_window"],windows=windows)
        check(stats["mentions"] == (28912 if split=="train" else 5359) and
              stats["exact_rows"]==stats["rows"] and all(stats[k]==0 for k in ERRORS), stats)
        scores.append(dict(encoder=name,policy=p.policy,split=split,**stats))
        print("alignment",name,split,stats["mentions"],"exact",stats["exact_rows"],flush=True)
    check(set(traces)==set(range(1,121)), "incomplete panel")
    table(d/G2_FILES[1],scores)
    with (d/G2_FILES[0]).open("x",encoding="utf8") as f:
        for j in sorted(traces):
            f.write(json.dumps(traces[j],sort_keys=True)+"\n")
    save(d/"G2_report.json",dict(**identity,phase="G2",created=now(),encoder=name,
        status="PASS",policy=POLICY[name],files=receipt(d,G2_FILES),sample=120,mentions=34271))


def run(folder, identity):
    g1(folder/"g1_coverage",identity)
    for name in MODELS:
        g2(name,folder/"g2_alignment"/name,identity)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--formal",action="store_true")
    args = parser.parse_args()
    release = contents()
    if args.formal:
        from gate import g0_evidence
        run(RESULTS, dict(release=release,mode="FORMAL",g0=g0_evidence(release)))
    else:
        run(WORK/"diagnostic",dict(release=release,mode="CPU_DIAGNOSTIC"))
