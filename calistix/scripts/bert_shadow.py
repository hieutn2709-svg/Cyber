"""Exploratory BERT raw-offset projection; never a new gold or model score.

Post hoc hypothesis on the 13 known edge cases, not independent validation.
No extension across internal gaps between two visible characters. Each extension
is a single missing character at an outer whitespace-delimited boundary.
"""
from collections import Counter
from pathlib import Path
import argparse
import hashlib
import json
from preflight_offsets import FILES, MODELS, verify_vendor


def projection(text, raw):
    """Pure text/token rule. No label, gold bound or sentence key is used."""
    result = list(raw)
    occupied = {i for a,b in raw for i in range(a,b)}
    used = set()
    for i,(s,e) in enumerate(raw):
        if s == e:
            continue
        a,b=s,e
        if (s and text[s-1]=="\x08" and not text[s].isspace()
                and (s==1 or text[s-2].isspace()) and s-1 not in occupied):
            a-=1
        if (e<len(text) and text[e]=="\u200d" and not text[e-1].isspace()
                and (e+1==len(text) or text[e+1].isspace()) and e not in occupied):
            b+=1
        added=set(range(a,s))|set(range(e,b))
        if used & added:
            raise ValueError("ambiguous projection")
        used.update(added)
        result[i]=(a,b)
    return result


def main(kit, output):
    from transformers import AutoTokenizer
    from vendor import aligner_research as align, bio_offsets
    from vendor.dual_offset_contract import prove_dual, RAW
    from vendor.global_token_identity import text_sha
    for name,h in FILES.items():
        if hashlib.sha256((kit/name).read_bytes()).hexdigest()!=h:
            raise ValueError("data hash")
    repo,rev=MODELS["bert"]
    tok=AutoTokenizer.from_pretrained(repo,revision=rev,use_fast=True,trust_remote_code=False)
    if not tok.is_fast:
        raise ValueError("expected fast tokenizer")
    labels=json.loads((kit/"configs/labels.json").read_text())
    mapping=dict((t,i) for i,t in enumerate(["O"]+[p+l for l in labels for p in ("B-","I-")]))
    fp=text_sha(tok.backend_tokenizer.to_str())
    report=dict(status="SHADOW_ONLY",official_E0="NOT_RUN",G3="NO_GO",revision=rev,
                script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                fingerprint=fp, files=FILES)
    for split,expected in [("train",28912),("dev",5359)]:
        c=Counter()
        for line in (kit/"data"/(split+".jsonl")).read_text(encoding="utf8").splitlines():
            row=json.loads(line)
            text=row["text"]
            meta=dict(tokenizer_fingerprint=fp,text_sha256=text_sha(text))
            ref=dict(tok(text,truncation=False,return_offsets_mapping=True,
                         return_special_tokens_mask=True,verbose=False),
                     **meta,truncation_side="right",special_count=2)
            windows=align.tokenizer_windows(tok,text,512,128)
            for i,w in enumerate(windows):
                w.update(meta,window_id=i)
            proof=prove_dual(text,windows,ref,RAW,512,128)
            full=ref["offset_mapping"]
            effective=projection(text,full)
            delta=sum(a!=b for a,b in zip(full,effective))
            c.update(rows=1,gold=len(row["entities"]),changed_tokens=delta,changed_rows=int(delta>0))
            projected=[{**w,"raw_offset_mapping":w["offset_mapping"],
                        "offset_mapping":w["offset_mapping"].copy()} for w in windows]
            for o in proof["occurrences"]:
                idx=o["global_ordinal"]
                if idx is not None:
                    w=projected[o["window_id"]]
                    raw=w["raw_offset_mapping"][o["token_index"]]
                    if full[idx+1]!=raw:
                        raise ValueError("token drift")
                    w["offset_mapping"][o["token_index"]]=effective[idx+1]
            def align_rows(views):
                return align.assign_labels(views,row["entities"],mapping,source_text=text,
                                           decoder=bio_offsets.decode_bio_spans)
            _,prev,old_conflicts=align_rows(windows)
            _,post,conflicts=align_rows(projected)
            c.update(raw_collisions=len(old_conflicts),shadow_collisions=len(conflicts))
            for a,b in zip(prev,post,strict=True):
                ok,now=a["roundtrip_pass"],b["roundtrip_pass"]
                c.update(raw_pass=int(ok),shadow_pass=int(now),fixed=int(now and not ok),
                         lost=int(ok and not now),still_failed=int(not ok and not now))
        if c["gold"]!=expected or c["raw_pass"]+c["fixed"]+c["still_failed"]!=expected:
            raise ValueError("denominator")
        report[split]=dict(c)
        print(split,dict(c),flush=True)
    with output.open("x") as f:
        json.dump(report,f,indent=2)
    print("SHADOW_REPLAY_COMPLETE",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kit",required=True,type=Path)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    verify_vendor(Path(__file__).resolve().parents[1]/"vendor/p3/p3_integration")
    main(a.kit,a.output)
