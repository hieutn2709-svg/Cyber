"""Merge masked AI reviews, audit their provenance and rescore saved predictions.
Run on the private review and replay bundles. No gold, approvals or model writes.
"""
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import combinations
from pathlib import Path
import argparse
import csv
import hashlib
import json
import sys

from overlap_screen import rows, key, FROZEN, TRACE
from paired_sensitivity import ORIGINAL, EVAL, check, compact, spans

FROMS = {
    "L": ("label_conflicts_287",287,"6fa5c92438f925b62dbc67c1e4ae1a7c641e3907d41adaaacc4bc29b38882540"),
    "R": ("review120_review",120,"b1d9f8835e28fdebe47fd0828ef0c39eca5129505f3ff93f9f0223202c46535c"),
    "H": ("historical_failures_review",16,"4561ef35200d011f27682845f470fbf5d89a779134f67955426000e3ace04635"),
    "A": ("external_review_34",34,"f5c6fe9ffa64e942a6a47ae7f79e150790bf3a1a7a883348da6739bd8a953e92")}
PILOT = "4bf5628c94d340ebad23f5471cd761e6"
ROOT = Path(__file__).resolve().parents[1]/"reports"
RPT = ROOT/"2026-12-16"
INPUT = "f21eae107a11a6d89ee21dbee3a16cdf6c268cfafde4ef392d80cd8a945289dc"


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def records(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def save(path, data, public=False):
    check(bool(data), "empty file")
    with path.open("x",newline="",encoding="utf-8" if public else "utf-8-sig") as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(data)


def index(path, ids):
    data=records(path)
    items={v["id"]:v for v in data}
    check(len(items)==len(data) and set(items)==set(ids),path.name+" ids")
    check(all(v and v.strip() for r in data for v in r.values()),path.name+" missing value")
    return items


def locate(row):
    return (row.get("split","dev"), row.get("dev_key",row.get("sentence_key")),
            int(row["start"]),int(row["end"]))


def panel(kit,forms):
    source={(s,key(r)):r for s,d in FROZEN.items() for r in rows(kit/"data"/(s+".jsonl"),d)}
    packet={}
    contexts=[]
    for t,(name,n,digest) in FROMS.items():
        path=forms/(name+".csv")
        check(sha(path)==digest,"unexpected form "+name)
        data=records(path)
        check(len(data)==n,"form count")
        if t=="A":
            external=data
            continue
        for i,row in enumerate(data,1):
            idx=f"{t}{i:03d}"
            part,k,a,b=locate(row)
            r=source[part,k]
            s=r["text"]
            check([a,b,row.get("dev_label",row.get("label"))] in r["entities"],"offset mismatch")
            if t=="L":
                check(row["case_id"]==idx and row["surface_sha256"]==
                      hashlib.sha256(s[a:b].encode()).hexdigest(),"conflict mismatch")
            contexts.append(dict(id=idx,surface=s[a:b],context=s[max(0,a-132):a]+"⟦"+s[a:b]+"⟧"+s[b:b+132]))
            packet[idx]=row
    raw="".join(json.dumps(r,ensure_ascii=False)+"\n" for r in contexts)
    check(hashlib.sha256(raw.encode()).hexdigest()==INPUT,"different blind prompt")
    return packet,external,raw


def vote(readers,k):
    c=Counter(r[k]["label"] for r in readers if r[k]["label"]!="uncertain"
              and r[k]["confidence"] in {"medium","high"})
    if not c or max(c.values())<2:
        return "uncertain",0
    return c.most_common(1)[0]


def concordance(keys,readers):
    # Each record is one unit. 'uncertain' is a category here only.
    result={}
    for i,j in combinations(range(3),2):
        a,b=[[readers[h][k]["label"] for k in keys] for h in (i,j)]
        n=len(a)
        matched=sum(x==y for x,y in zip(a,b,strict=True))
        p=sum(v*Counter(b)[t] for t,v in Counter(a).items())/(n*n)
        result["ABC"[i]+"ABC"[j]]=dict(same=matched,n=n,observed=round(matched/n,4),
            kappa=round((matched/n-p)/(1-p),4) if p<1 else None)
    return result


def entities(packet, votes, dest, labels):
    readers=[index(votes/(t+".csv"),packet) for t in "ABC"]
    for rd in readers:
        check(all(v["label"] in labels and v["confidence"] in ("high","medium","low")
                  for v in rd.values()),"reader vocabulary")
    decisions={k:vote(readers,k) for k in packet}
    adjudication=index(votes/"adjudication.csv",[k for k,v in decisions.items() if v[1]<3])
    check(all(v["label"] in labels for v in adjudication.values()),"invalid second review")
    tech=index(votes/"offset_review.csv",[f"{t}{i:03}" for t,n in (("H",16),("O",8))
                                          for i in range(1,n+1)])
    seen=defaultdict(list)
    for k,r in packet.items():
        seen[locate(r)].append(k)
    check(all(len({decisions[k] for k in ids})==1 for ids in seen.values()),"duplicate target disagreement")
    stats={"targets":len(seen),"panel_rows":len(packet),"repeat_groups":[g for g in seen.values() if len(g)>1]}
    todo=[]
    for t in "LRH":
        c,dist=Counter(),Counter()
        group=[k for k in packet if k[0]==t]
        for k in group:
            r=packet[k]
            lab,n=decisions[k]
            for i,rd in enumerate(readers,1):
                r["reader_"+str(i)]=rd[k]["label"]
                r["confidence_"+str(i)]=rd[k]["confidence"]
                r["reason_"+str(i)]=rd[k]["rationale"]
            post=adjudication.get(k)
            final=lab if n==3 or (n==2 and post["label"]==lab) else "uncertain"
            stage=("UNANIMOUS" if n==3 else "SUPPORTED" if final!="uncertain"
                   else "CONTESTED" if n==2 else "INSUFFICIENT")
            c[stage]+=1
            dist[final]+=1
            ref=r.get("dev_label",r.get("label"))
            if final!="uncertain":
                c["same_original" if final==ref else "other_original"]+=1
                if t=="L" and final!=ref:
                    c["same_train" if final==r["train_labels"] else "neither_source"]+=1
            r.update(id=k,decision=final,rationale=post["rationale"] if post else r["reason_3"],
                     stage=stage,initial_vote=lab,eligible_support=n,
                     second_review=post["label"] if post else "NOT_NEEDED",
                     duplicate_ids=";".join(seen[locate(r)]),scope="AI_RESEARCH_ONLY")
            if t=="H":
                r.update(offset_action=tech[k]["action"],offset_reason=tech[k]["rationale"])
            if final=="uncertain":
                todo.append(dict(id=k,source_key=locate(r)[1],start=r["start"],end=r["end"],
                    original=ref,reason=r["rationale"],status=stage,first_vote=lab,
                    reader_A=r["reader_1"],reader_B=r["reader_2"],reader_C=r["reader_3"],
                    after_review=r["second_review"]))
        stats[t]=dict(rows=len(group),counts=dict(c),labels=dict(dist),agreement=concordance(group,readers))
        save(dest/(FROMS[t][0]+".csv"),[packet[k] for k in group])
    save(dest/"pending.csv",todo)
    events=read(RPT/"offset_events.json")
    check(len(events)==8,"event count")
    save(dest/"overlap_review.csv",[{**tech[f"O{i:03}"],**r} for i,r in enumerate(events,1)])
    return stats

def review_unresolved(kit, votes, dest):
    pending=records(dest/"pending.csv")
    dev={key(r):r["text"] for r in rows(kit/"data/dev.jsonl",FROZEN["dev"])}
    ids=[v["id"] for v in pending]
    contexts=[]
    for r in pending:
        s=dev[r["source_key"]]
        a,b=int(r["start"]),int(r["end"])
        contexts.append(dict(id=r["id"],target=s[a:b],
            context=s[max(0,a-600):a]+"⟦"+s[a:b]+"⟧"+s[b:b+600]))
    raw="".join(json.dumps(t,ensure_ascii=False)+"\n" for t in contexts)
    check((votes/"extended.jsonl").read_bytes()==raw.encode(),"extended input")
    d,e=[index(votes/(k+".csv"),ids) for k in "DE"]
    codes=Counter()
    for r in pending:
        k=r["id"]
        for t,db in (("D",d),("E",e)):
            check(db[k]["label"]=="uncertain" and db[k]["code"] in
                  ("AMBIGUOUS","OUT_OF_SCOPE","BOUNDARY"),"different review: inspect")
            r["code_"+t]=db[k]["code"]
            r["reason_"+t]=db[k]["rationale"]
        r["diagnosis"]=d[k]["code"] if d[k]["code"]==e[k]["code"] else "MIXED"
        codes[r["diagnosis"]]+=1
    save(dest/"extended_review.csv",pending)
    return dict(n=len(ids),codes=dict(codes),sha256=sha(votes/"extended.jsonl"))


def provenance(data,votes,dest):
    ids=[r["report"] for r in data]
    rd=[index(votes/("ext"+k+".csv"),ids) for k in "AB"]
    groups=[]
    for db in rd:
        sets={k:frozenset(v for v in ids if db[k]["group"]==db[v]["group"]) for k in ids}
        check(all(db[k]["group"]==min(sets[k]) and db[k]["decision"] in ("STANDALONE","GROUP","CHECK")
                  for k in ids),"group inconsistency")
        groups.append(sets)
    pair_sets=[{(a,b) for a,b in combinations(ids,2) if b in g[a]} for g in groups]
    common=pair_sets[0]&pair_sets[1]
    union=pair_sets[0]|pair_sets[1]
    links=read(RPT/"external_pairs.json")["pairs"]
    exact={(r["report_a"],r["report_b"]) for r in links}
    for r in data:
        k=r["report"]
        block={k}
        while True:
            more=set.union(block,*(g[item] for g in groups for item in block))
            if more==block:
                break
            block=more
        flag=any(groups[0][v]!=groups[1][v] or any(q[v]["decision"]=="CHECK" for q in rd) for v in block)
        status="CHECK_LINK" if flag else "KEEP_TOGETHER" if len(block)>1 else "NO_LINK_FOUND"
        for i,q in enumerate(rd,1):
            r["reader_"+str(i)]=q[k]["decision"]+":"+q[k]["group"]
            r["reason_"+str(i)]=q[k]["rationale"]
        r.update(id=k,decision=status,rationale=("Thận trọng: tạm xếp chung, cần xác minh. " if flag else
                  "Hai lượt đọc nhất trí. ")+r["reason_1"]+" / "+r["reason_2"],
                 safe_block=min(block),block_members=";".join(sorted(block)),scope="PLANNING_ONLY")
    save(dest/"external_review_34.csv",data)
    return dict(reports=len(ids),blocks=len({v["safe_block"] for v in data}),
                by_status=dict(Counter(v["decision"] for v in data)),
                common_edges=sorted(common),disputed_edges=sorted(union-common),
                common_no_word_match=sorted(common-exact),matching_text_pairs=len(exact),
                upstream_labels_read=False,scored=False)


def envelope(docs, candidates, labels):
    """Exact micro-F1 difference range. One shared reference type per span.

    Each policy has a constant denominator when only types change. Optimize
    the difference jointly, never by giving the two policies different golds.
    """
    total=sum(len(g) for g,_,_ in docs.values())
    dp=total+sum(len(p) for _,p,_ in docs.values())
    dq=total+sum(len(q) for _,_,q in docs.values())
    def contribution(k,a,b,t):
        _,p,q=docs[k]
        return Fraction(200*int((a,b,t) in q),dq)-Fraction(200*int((a,b,t) in p),dp)
    fixed=sum(contribution(k,a,b,t) for k,(g,_,_) in docs.items() for a,b,t in g
              if (k,a,b,t) not in candidates)
    result={}
    for mode in ("either_source","all_21"):
        bounds=[]
        for (k,a,b,t),r in candidates.items():
            allowed=labels if mode=="all_21" else (t,r["train_labels"])
            bounds.append([contribution(k,a,b,x) for x in allowed])
        result[mode]=dict(min_pp=round(float(fixed+sum(map(min,bounds))),5),
                          max_pp=round(float(fixed+sum(map(max,bounds))),5),
                          influential=sum(min(z)!=max(z) for z in bounds))
    return dict(prefix_denominator=dp,window_denominator=dq,**result)


def sensitivity(kit,archive,packet,public):
    check(sha(kit/"evaluator/tier2_eval_independent.py")==EVAL,"scorer mismatch")
    sys.path.insert(0,str(kit/"evaluator"))
    from tier2_eval_independent import score
    ref=read(ROOT/"2026-12-13/window_audit.json")
    check(read(archive/"export/RUN_IDENTITY.json")["run_id"]==ref["run_id"]==PILOT,"different pilot")
    dev=rows(kit/"data/dev.jsonl",FROZEN["dev"])
    original=rows(archive/"export/DEV_PREDICTIONS.jsonl",ORIGINAL)
    window=rows(archive/"trace.jsonl",TRACE)
    docs={}
    for d,x,y in zip(dev,original,window,strict=True):
        k=key(d)
        check(k==x["doc_id"]==y["doc_id"] and x["entities"]==d["entities"] and k not in docs,"row")
        docs[k]=(spans(d),spans(x,"predictions"),spans(y,"predictions"))
    check(len(docs)==1385,"dev size")
    candidates={}
    for idx,r in packet.items():
        if idx[0]!="L":
            continue
        split,k,a,b=locate(r)
        check(split=="dev" and ";" not in r["train_labels"] and
              (a,b,r["dev_label"]) in docs[k][0],"conflict coordinate")
        candidates[k,a,b,r["dev_label"]]=r
    check(len(candidates)==287,"conflict duplication")
    check(all(len(g)==len({(a,b) for a,b,_ in g}) for g,_,_ in docs.values()),"nested label tie")
    extrema=envelope(docs,candidates,read(kit/"configs/labels.json"))
    result=[]
    for setting in ("original","unanimous_only","reviewed","two_or_more","train_type","boundary_only"):
        cases=[]
        switches=0
        for k,(g,p,q) in docs.items():
            alt=set()
            for a,b,l in g:
                new=l
                r=candidates.get((k,a,b,l))
                if r:
                    if setting=="train_type":
                        new=r["train_labels"]
                    if setting=="unanimous_only" and r["stage"]=="UNANIMOUS":
                        new=r["decision"]
                    if setting=="two_or_more" and r["initial_vote"]!="uncertain":
                        new=r["initial_vote"]
                    if setting=="reviewed" and r["decision"]!="uncertain":
                        new=r["decision"]
                switches+=int(new!=l)
                alt.add((a,b,new))
            triple=(alt,p,q)
            if setting=="boundary_only":
                triple=tuple({(a,b,"SPAN") for a,b,_ in seq} for seq in triple)
            check(all(len(a)==len(b) for a,b in zip(triple,(g,p,q),strict=True)),"collapsed span")
            cases.append((k,*triple))
        x,y=[compact(score((r[0],r[1],r[j]) for r in cases)) for j in (2,3)]
        if setting=="original":
            check(x==compact(ref["original"]) and y==compact(ref["window"]),"baseline drift")
        if setting!="boundary_only":
            diff=200*y["tp"]/extrema["window_denominator"]-200*x["tp"]/extrema["prefix_denominator"]
            limit=extrema["either_source" if setting in ("original","train_type") else "all_21"]
            check(limit["min_pp"]-0.00001<=diff<=limit["max_pp"]+0.00001,"outside exact extrema")
        check(x["tp"]+x["fn"]==y["tp"]+y["fn"]==5359,"gold support changed")
        result.append(dict(setting=setting,changed_types=switches if setting!="boundary_only" else "NA",
                   prefix_tp=x["tp"],prefix_fp=x["fp"],prefix_fn=x["fn"],prefix_F1=x["micro_F1"],
                   window_tp=y["tp"],window_fp=y["fp"],window_fn=y["fn"],window_F1=y["micro_F1"],
                   difference_displayed_pp=round(y["micro_F1"]-x["micro_F1"],2)))
    save(public/"scores.csv",result,public=True)
    return dict(conflicts=len(candidates),dev_rows=len({k[0] for k in candidates}),reference_rows=len(docs),
                prefix=ORIGINAL,window=TRACE,scorer=EVAL,run_id=PILOT,extrema=extrema)


def main(kit,forms,archive,votes,out):
    packet,external,raw=panel(kit,forms)
    check((votes/"blind.jsonl").read_bytes()==raw.encode(),"blind packet mismatch")
    labels=set(read(kit/"configs/labels.json"))
    check(len(labels)==21 and sha(kit/"configs/labels.json")==read(RPT/"audit.json")["frozen"]["configs/labels.json"],"label mismatch")
    dest=out/"private"
    public=out/"summary"
    dest.mkdir(exist_ok=False,parents=True)
    public.mkdir(exist_ok=False)
    report=dict(scope="POST_HOC_AI_ONLY",G3="NO_GO",E0_runs=0,external_evaluation=False,
                human_signoff=False,gold_modified=False,training=False,
                blind_sha256=INPUT,vote_hashes={k:sha(votes/(k+".csv")) for k in
                ("A","B","C","D","E","adjudication","extA","extB","offset_review")})
    report["entities"]=entities(packet,votes,dest,labels|{"uncertain"})
    report["extended"]=review_unresolved(kit,votes,dest)
    report["external"]=provenance(external,votes,dest)
    report["scoring"]=sensitivity(kit,archive,packet,public)
    (public/"results.json").write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")
    print("AI_REVIEW_REPLAY_OK", report["entities"]["targets"], report["external"]["blocks"])
    print((public/"scores.csv").read_text())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("kit","forms","archive","votes","out"):
        p.add_argument("--"+name,required=True,type=Path)
    main(**vars(p.parse_args()))
