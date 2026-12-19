"""Build the non-training CaliSTIX AI reference and external source register.
The two ZIPs are private. Only publish the summary/ directory. No training or gate writes.
"""
import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys
import tempfile
import zipfile

from overlap_screen import key, rows, FROZEN, TRACE
from paired_sensitivity import ORIGINAL, EVAL, check, compact
from ai_review import PILOT, locate, records, save, sha

PAIRS={"review":"6288763a7e19dccb9e8df501faa6c15d5ba7712491c19315fb58dde6d11b2620",
       "replay":"ac12e510bf8e0460edfa78f58596617051cfdf33e044fc09f20323d47c8a1ac0"}
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/"reports/2026-12-16"
PROTOCOL=ROOT/"vendor/p3/configs/transformer_protocol.json"
KEYS=("threat-actor","identity","attack-pattern","vulnerability","malware","tool","file","indicator")


def dump(f,v):
    with f.open("x",encoding="utf8") as out:
        json.dump(v,out,ensure_ascii=False,indent=2,sort_keys=True)
        out.write("\n")


def load(f):
    return json.loads(f.read_text(encoding="utf8"))


def unpack(src,folder):
    check(sha(src)==PAIRS[folder.name], "wrong input: "+folder.name)
    with zipfile.ZipFile(src) as z:
        check(len(z.namelist())==len(set(z.namelist())) and
              not any(Path(n).is_absolute() or ".." in Path(n).parts for n in z.namelist()),"paths")
        z.extractall(folder)


def consolidate(kit,forms,labels,private):
    by_id={}
    ledger={}
    changed=Counter()
    for split,checksum in FROZEN.items():
        for row in rows(kit/"data"/(split+".jsonl"),checksum):
            for a,b,t in row["entities"]:
                pos=(split,key(row),a,b)
                check(pos not in by_id and t in labels and a<b<=len(row["text"]),"span")
                by_id[pos]=t
    stages=Counter()
    eligible=set()
    for name,prefix,n in [("label_conflicts_287","L",287),("review120_review","R",120),
                          ("historical_failures_review","H",16)]:
        rr=records(forms/(name+".csv"))
        check([v["id"] for v in rr]==[f"{prefix}{i:03}" for i in range(1,n+1)],"order")
        for r in rr:
            pos=locate(r)
            orig=by_id[pos]
            check(orig==r.get("dev_label",r.get("label")) and r["scope"]=="AI_RESEARCH_ONLY","source")
            keep=r["decision"]=="uncertain"
            use=orig if keep else r["decision"]
            check(use in labels and keep==(r["stage"] in ("INSUFFICIENT","CONTESTED")),"decision")
            stages[r["stage"]]+=1
            split,doc,a,b=pos
            val=dict(split=split,source_key=doc,start=a,end=b,original_type=orig,reference_type=use,
                     selection="PRESERVE_SOURCE" if keep else "AI_PROPOSAL",changed=use!=orig)
            prior=ledger.setdefault(pos,dict(**val,ids=[]))
            check(all(prior[k]==v for k,v in val.items()),"conflicting repeated mention")
            prior["ids"].append(r["id"])
            if not keep:
                eligible.add(pos)
    check(len(eligible)==378 and len(ledger)==418 and sum(stages.values())==423,"deduplication")
    uncertain={k for v in ledger.values() if v["selection"]=="PRESERVE_SOURCE" for k in v["ids"]}
    check(uncertain=={r["id"] for r in records(forms/"extended_review.csv")} and len(uncertain)==40,"fallback")
    ordered=[]
    for pos,t in sorted(ledger.items()):
        if t["changed"]:
            changed[pos[0]]+=1
        ordered.append(dict(**{k:v for k,v in t.items() if k!="ids"},row_ids=";".join(t["ids"])))
    save(private/"reference_418.csv",ordered)
    save(private/"preserved_40.csv",[v for v in ordered if v["selection"]=="PRESERVE_SOURCE"])
    stats=dict(form_records=sum(stages.values()),proposal_records=stages["UNANIMOUS"]+stages["SUPPORTED"],
               preserved=len(uncertain),unique_positions=len(ordered),unique_proposals=len(eligible),
               changed_positions=dict(changed),counts=dict(stages),
               unique_proposals_already_same=len(eligible)-sum(changed.values()))
    return ledger,stats


def paired(kit,arc,ledger,labels,private,summary):
    check(load(arc/"export/RUN_IDENTITY.json")["run_id"]==PILOT and
          sha(kit/"evaluator/tier2_eval_independent.py")==EVAL,"scorer/run")
    sys.path.insert(0,str(kit/"evaluator"))
    from tier2_eval_independent import score
    dev=rows(kit/"data/dev.jsonl",FROZEN["dev"])
    pre=rows(arc/"export/DEV_PREDICTIONS.jsonl",ORIGINAL)
    win=rows(arc/"trace.jsonl",TRACE)
    panel=defaultdict(list)
    classified=Counter()
    per_case=[]
    for r,x,y in zip(dev,pre,win,strict=True):
        k=key(r)
        check(k==x["doc_id"]==y["doc_id"] and r["entities"]==x["entities"],"wrong dev order")
        gt,lp,all_refs=[],[],[]
        p,q=[set(map(tuple,z["predictions"])) for z in (x,y)]
        for a,b,t in r["entities"]:
            item=ledger.get(("dev",k,a,b))
            h=item["reference_type"] if item else t
            l=h if item and any(v.startswith("L") for v in item["ids"]) else t
            gt.append((a,b,t))
            lp.append((a,b,l))
            all_refs.append((a,b,h))
            if t!=h:
                tag="L" if l!=t else "additional"
                delta={}
                for name,pred in [("prefix",p),("window",q)]:
                    d=int((a,b,h) in pred)-int((a,b,t) in pred)
                    effect={1:"gain",-1:"loss",0:"unchanged"}[d]
                    classified[name+"_"+effect]+=1
                    delta[name+"_effect"]=effect
                per_case.append(dict(source_key=k,start=a,end=b,original=t,alternative=h,panel=tag,**delta))
        for tier,v in [("original",gt),("conflicts_only",lp),("full_reference",all_refs)]:
            panel[tier].append((k,v,p,q))
    check(len(per_case)==199 and sum(v["panel"]=="L" for v in per_case)==168,"double counting")
    save(private/"dev_effects.csv",per_case)
    # No source texts and no alternate train dataset. These records are for the scorer only.
    with (private/"dev_scoring_reference.jsonl").open("x",encoding="utf8") as out:
        for k,refs,_,_ in panel["full_reference"]:
            out.write(json.dumps(dict(doc_id=k,reference_only=refs,scope="DEV_AI_SENSITIVITY_ONLY"))+"\n")
    scores,per_label=[],[]
    for tier,items in panel.items():
        for j,policy in [(2,"prefix"),(3,"window")]:
            result=score((d[0],d[1],d[j]) for d in items)
            check(result["tp"]+result["fn"]==5359 and len(items)==1385,"support")
            scores.append(dict(reference=tier,policy=policy,**compact(result)))
            for lab in labels:
                metr=result["per_label"].get(lab)
                check(metr is not None,"missing label")
                per_label.append(dict(reference=tier,policy=policy,label=lab,proposed_priority=lab in KEYS,**metr))
    for pol in ("prefix","window"):
        base,part,full=[r for r in scores if r["policy"]==pol]
        check(full["tp"]-base["tp"]==classified[pol+"_gain"]-classified[pol+"_loss"],"effect count")
        check(base["tp"]+base["fp"]==full["tp"]+full["fp"],"prediction drift")
    check([v["tp"] for v in scores[:4]]==[1737,3042,1742,3076],"failed reproduction")
    save(summary/"paired_scores.csv",scores,True)
    save(summary/"per_label.csv",per_label,True)
    return dict(effect_on_changed_positions=dict(classified),predictions_refit=False,run_id=PILOT,
                evaluable_dev_rows=len(dev),dev_mentions=5359,prefix_sha256=ORIGINAL,window_sha256=TRACE)

def group_external(replay,forms,private,summary):
    pin=load(BASE/"external_inputs.json")
    rr=records(forms/"external_review_34.csv")
    blocks=defaultdict(list)
    public=[]
    for i,(meta,r) in enumerate(zip(pin["sources"],rr,strict=True),1):
        k=r["report"]
        check(k==f"A{i:02}" and r["scope"]=="PLANNING_ONLY","report ID")
        path=Path(meta["path"])
        check(path.parent==Path("AnnoCTR/text/test") and path.suffix==".txt","text only")
        f=replay/"outside"/path
        check(sha(f)==r["text_sha256"] and len(f.read_bytes())==meta["size"],"wrong text")
        blocks[r["safe_block"]].append(k)
        public.append(dict(report=k,block=r["safe_block"],source=r["source"],status=r["decision"],
                   sha256=r["text_sha256"],content_tokens=int(r["roberta_content_tokens"]),
                   windows_512=int(r["windows512"])))
    check(len(blocks)==28 and len(public)==34 and len({r["sha256"] for r in public})==34,"report counts")
    check(all(";".join(blocks[r["safe_block"]])==r["block_members"] for r in rr),"block split")
    save(summary/"external_register.csv",public,True)
    queue=[]
    for k,ids in blocks.items():
        group=[r for r in public if r["block"]==k]
        check(len({r["status"] for r in group})==1,"block status mismatch")
        queue.append(dict(block=k,members=";".join(ids),reports=len(ids),status=group[0]["status"],
               tokens=sum(r["content_tokens"] for r in group),windows=sum(r["windows_512"] for r in group),
               use="PROVENANCE_REVIEW" if group[0]["status"]=="CHECK_LINK" else "PENDING_LABEL_MAPPING"))
    save(summary/"external_blocks.csv",queue,True)
    save(private/"external_disputes.csv",[r for r in rr if r["decision"]=="CHECK_LINK"])
    return dict(reports=len(rr),provisional_blocks=len(queue),unresolved_blocks=[
              q["block"] for q in queue if q["status"]=="CHECK_LINK"],
              reports_pending_source_check=sum(r["status"]=="CHECK_LINK" for r in public),
              content_tokens=sum(q["tokens"] for q in queue),windows_512=sum(q["windows"] for q in queue),
              block_manifest=sha(summary/"external_blocks.csv"),text_manifest=sha(summary/"external_register.csv"),
              upstream_commit=pin["commit"],labels_accessed=False,holdout_certified=False,scored=False)


def preflight(replay,summary,labels):
    proto=load(PROTOCOL)
    check(sha(PROTOCOL)=="956c7e41cf6fc7d157ca6c7b44bf4edf5b40790eb9260b2060fe9381acde22ba","protocol drift")
    check(all(proto["data"][k+"_sha256"]==v for k,v in FROZEN.items()) and
          proto["evaluator"]["sha256"]==EVAL and set(KEYS)<=set(labels),"inputs")
    expected=load(replay/"expected.json")
    for f,h in expected.items():
        check(Path(f).name==f and sha(BASE/f)==h,"prior audit drift "+f)
    tech=load(BASE/"audit.json")
    sched=[]
    evidence={}
    for model in proto["models"]:
        k=model["name"]
        t=tech["by_encoder"][k]
        check(t["revision"]==model["revision"] and t["recorded_G0"]=="PASS"
              and t["sample_mentions"]==120,"historical evidence")
        raw_report=load(replay/"archive"/("g2"+k[0])/"G2_report.json")
        check(raw_report["status"]==t["archived_G2_status"],"historical G2")
        evidence[k]=dict(g0_recorded=t["recorded_G0"],g2_archived=raw_report["status"],
              candidate_failures=sum(t[s]["gold"]-t[s]["after"] for s in FROZEN),
              candidate_bio_changes=sum(t[s]["bio_changes"] for s in FROZEN),
              archived_sample=t["sample_mentions"],historical_revision=t["revision"])
        for seed in proto["E0"]["seeds"]:
            sched.append(dict(experiment_id=f"E0_{k}_S{seed}",model_id=model["model_id"],
                          revision=model["revision"],seed=seed,status="BLOCKED_NO_G3",
                          **{a:b for a,b in proto["E0"].items() if a not in ("seeds","runs")}))
    check(len(sched)==proto["E0"]["runs"]==len({s["experiment_id"] for s in sched})==9,"matrix")
    save(summary/"e0_plan_only.csv",sched,True)
    dump(summary/"readiness.json",dict(kind="EVIDENCE_INVENTORY_ONLY",verified_source=sha(PROTOCOL),
        protocol=proto["protocol_version"],assignment_status=proto["assignment_status"],
        protocol_approval_roles=proto["G3"]["required_approvals"],attestations_required_by_handover=3,
        proposed_key_labels=KEYS,key_label_status="PROPOSED_ONLY",input_sha256=FROZEN,
        labels_sha256=sha(replay/"kit/configs/labels.json"),scorer_sha256=EVAL,models=evidence,
        g3="NO_GO",e0_runs_started_by_this_build=0,original_verify_gate="NOT_RUN_UNAVAILABLE",
        missing_in_examined_inputs=["governance/TEAM_PROTOCOL_LOCK_v1.1.json (signed)",
            "governance/key_labels_approval_v1.1.json (approved)","G2 release acceptance",
            "results/gate_approval.json (3 confirmations)","scripts/verify_gate.py",
            "scripts/prepare_gate_approval.py","scripts/run_e0_9runs.sh","E0_CONFIG_PARITY_CHECK.csv",
            "package_manifest.json (training release)"]))


def main(review,replay,out):
    private=out/"private"
    summary=out/"summary"
    out.mkdir(parents=True,exist_ok=False)
    private.mkdir()
    summary.mkdir()
    with tempfile.TemporaryDirectory() as tmp:
        a,b=Path(tmp)/"review",Path(tmp)/"replay"
        unpack(review,a)
        unpack(replay,b)
        kit,arc,forms=b/"kit",b/"archive",a/"forms"
        labels=load(kit/"configs/labels.json")
        check(len(set(labels))==21 and sha(kit/"configs/labels.json")==load(BASE/"audit.json")["frozen"]["configs/labels.json"],"labels")
        check(sha(a/"summary/results.json")==sha(BASE/"ai_review/results.json"),"prior results")
        ledger,stats=consolidate(kit,forms,labels,private)
        preflight(b,summary,labels)
        scores=paired(kit,arc,ledger,labels,private,summary)
        groups=group_external(b,forms,private,summary)
        dump(summary/"reference_manifest.json",dict(as_of_local="2026-12-17",purpose="AI_REFERENCE_ONLY",
            input_zip_sha256=PAIRS,gold_edited=False,training_performed=False,human_labels_certified=False,
            review=stats,scoring=scores,external=groups,
            files={str(f.relative_to(out)):sha(f) for f in sorted(out.rglob("*")) if f.is_file()}))
        print(stats, scores["effect_on_changed_positions"],groups["provisional_blocks"])
        print((summary/"paired_scores.csv").read_text())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for f in ("review","replay","out"):
        p.add_argument("--"+f,required=True,type=Path)
    main(**vars(p.parse_args()))
