"""Diagnostic only. Pinned fast tokenizers, no encoder weights, no E0.

Run from this repo with --kit pointing at the hash-verified extracted training
kit. The aggregate JSON excludes source text. Each encoder gets its own file.
"""
from collections import Counter
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

MODELS = {
    "roberta": [
        "FacebookAI/roberta-base",
        "e2da8e2f811d1448a5b465c236feacd80ffbac7b"
    ],
    "bert": [
        "google-bert/bert-base-cased",
        "5532cc56f74641d4bb33641f5c76a55d11f846e0"
    ],
    "securebert": [
        "cisco-ai/SecureBERT2.0-base",
        "dfd18e09f1a0e7b660b2a3fcf4030252c3e08dfa"
    ]
}
VENDOR = {
    "aligner_research": "9738fdaf0c1a78572842c5e04734d6230db79054",
    "global_token_identity": "fd8e0ef8fd73eb8887f415226e6157e6733a6fea",
    "decoder_securebert": "3a4ac00049c75047defcdd741c3e1aa93c962f59",
    "effective_offset_trim": "1854a87249f5aa2db1f339e99e82a462d6a393a1",
    "bio_offsets": "46d404010da95cfbc765cb970297be8a1233e528",
    "dual_offset_contract": "bd3e2d4283bdd2080774f7c92c6fad9987c39142",
    "decoder_roberta": "d6761d043b6312da1378af25f01d981e3db2d667",
    "offset_contract": "5e619819d586892e6091626a61a0d7be3ccb41eb"
}
FILES = {"data/train.jsonl":"ba267cd227359e6803eee523d65de2f97de33b92d1a9067afc4503eb9587c863",
         "data/dev.jsonl":"7869c17378f23cc0ebf5ebc2932f414999ec6db8d8f3074a729e15bf9ee29462",
         "configs/labels.json":"caf5de7c75d27f05af1d3a36cd45b5e20fd4cf09fcc6c87d43ec6abefda1f459"}


def verify_vendor(root):
    for name, pin in VENDOR.items():
        b=(root/"vendor"/(name+".py")).read_bytes()
        digest=hashlib.sha1(f"blob {len(b)}\0".encode()+b).hexdigest()
        if digest!=pin:
            raise ValueError("vendor blob mismatch: "+name)
    sys.path.insert(0,str(root))


def replay(kit, name, out):
    import transformers, tokenizers
    from transformers import AutoTokenizer
    from vendor import aligner_research as align
    from vendor import decoder_roberta, decoder_securebert, bio_offsets
    from vendor.dual_offset_contract import prove_dual, RAW, TRIM
    from vendor.effective_offset_trim import effective_offset_trim
    from vendor.global_token_identity import IdentityBlocked, text_sha

    decoder={"roberta":decoder_roberta,"securebert":decoder_securebert,"bert":bio_offsets}[name]
    policy=TRIM if name=="securebert" else RAW
    repo, rev=MODELS[name]
    tok=AutoTokenizer.from_pretrained(repo,revision=rev,use_fast=True,trust_remote_code=False)
    if not tok.is_fast or tok.truncation_side!="right" or tok.num_special_tokens_to_add()!=2:
        raise ValueError("unsupported tokenizer")
    labels=json.loads((kit/"configs/labels.json").read_text())
    mapping={t:i for i,t in enumerate(["O"]+[p+l for l in labels for p in ("B-","I-")])}
    fingerprint=text_sha(tok.backend_tokenizer.to_str())
    data=dict(scope="POST_PILOT_TOKENIZER_DIAGNOSTIC_ONLY",G3="NO_GO",official_E0="NOT_RUN",
              encoder=name,model=repo,revision=rev,backend_serialization_sha256=fingerprint,
              script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              transformers=transformers.__version__,tokenizers=tokenizers.__version__,
              alignment=policy,files=FILES,max_length=512,overlap=128,splits={})
    start=time.monotonic()
    for split, total in (("train",28912),("dev",5359)):
        counts=Counter()
        reasons=Counter()
        failcases=[]
        controls=Counter()
        for line in (kit/"data"/(split+".jsonl")).read_text(encoding="utf8").splitlines():
            row=json.loads(line)
            text=row["text"]
            info={"text_sha256":text_sha(text),"tokenizer_fingerprint":fingerprint}
            ref=dict(tok(text,truncation=False,return_offsets_mapping=True,
                         return_special_tokens_mask=True,verbose=False),
                     **info,truncation_side="right",special_count=2)
            windows=align.tokenizer_windows(tok,text,max_length=512,stride=128)
            for wi,w in enumerate(windows):
                w.update(info,window_id=wi)
            for w in [ref]+windows:
                w["raw_offset_mapping"]=w["offset_mapping"]
                if policy==TRIM:
                    w["offset_mapping"]=effective_offset_trim(text,w["raw_offset_mapping"])
            counts.update(rows=1,windows=len(windows),gold=len(row["entities"]))
            try:
                prove_dual(text,windows,ref,policy,max_length=512,stride=128)
                counts["ordinal_proof_rows"]+=1
            except IdentityBlocked as error:
                reasons["PROOF_"+error.reason]+=1
            items,ledger,collisions=align.assign_labels(windows,row["entities"],mapping,
                source_text=text,decoder=decoder.decode_bio_spans)
            counts["collisions"]+=len(collisions)
            counts["legacy_offset_events"]+=len(align.find_inconsistent_overlap_offsets(windows))
            for entry in ledger:
                if entry["roundtrip_pass"]:
                    counts["pass"]+=1
                else:
                    reasons[entry["reason"]]+=1
                    s,e=entry["start"],entry["end"]
                    controls.update(f"U+{ord(c):04X}" for c in text[s:e] if c in "\x08\u200d")
                    if len(failcases)<20:
                        failcases.append([row["source"],row["sent_id"],s,e,entry["label"],entry["reason"]])
        if counts["gold"]!=total:
            raise ValueError("gold drift")
        counts["fail"]=total-counts["pass"]
        data["splits"][split]=dict(counts=counts,issues=reasons,controls=controls,examples=failcases)
        print(name,split,dict(counts),dict(reasons),flush=True)
    data["seconds"]=round(time.monotonic()-start,3)
    with (out/(name+".txt")).open("x") as f:
        json.dump(data,f,indent=2)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kit",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--encoder",choices=[*MODELS,"all"],default="all")
    args=p.parse_args()
    verify_vendor(Path(__file__).resolve().parents[1]/"vendor/p3/p3_integration")
    for path,h in FILES.items():
        if hashlib.sha256((args.kit/path).read_bytes()).hexdigest()!=h:
            raise ValueError("unexpected data: "+path)
    args.output.mkdir(exist_ok=True,parents=True)
    for name in MODELS if args.encoder=="all" else [args.encoder]:
        if (args.output/(name+".txt")).exists():
            raise FileExistsError("Refusing to overwrite: "+name)
        replay(args.kit,name,args.output)
    print("TOKENIZER_REPLAY_FINISHED",flush=True)
