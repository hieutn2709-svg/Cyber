"""Text-only screening of upstream reports. Does not access annotations or score a model."""
import argparse
import csv
import hashlib
import itertools
import json
from pathlib import Path
import re
import unicodedata

from tokenizers import Tokenizer
from overlap_screen import FROZEN, rows

COMMIT = "d510b6949e1938d47c93a43eedd562dc538439dc"
BACKEND = "619c489172128a50e2c01d625d84f4ea170160f0cce2f94434c606f1255a7dc5"


def normalize(text):
    return re.findall(r"[^\W_]+", unicodedata.normalize("NFKC",text).casefold())


def shingles(seq,n):
    for i in range(len(seq)-n+1):
        yield tuple(seq[i:i+n])


def sha(b):
    return hashlib.sha256(b).hexdigest()


def require(ok,reason):
    if not ok:
        raise ValueError(reason)


def check_split(data, docs):
    # Restrict the comparison index to external inputs; never concatenate rows.
    index = {t for d in docs for t in d["grams10"]}
    index20 = {t for d in docs for t in d["grams20"]}
    raw = {d["text"][i:i+80] for d in docs for i in range(len(d["text"])-79)}
    seen, seen20, exact = set(), set(), set()
    for row in data:
        s = row["text"]
        tokens = normalize(s)
        seen.update(t for t in shingles(tokens,10) if t in index)
        seen20.update(t for t in shingles(tokens,20) if t in index20)
        exact.update(s[i:i+80] for i in range(len(s)-79) if s[i:i+80] in raw)
    return [(sum(d["text"][i:i+80] in exact for i in range(len(d["text"])-79)),
             len(d["grams10"] & seen),len(d["grams20"] & seen20)) for d in docs]


def screen(kit, tokenizer, src, lock, out):
    pin = json.loads(lock.read_text())
    require(pin["commit"]==COMMIT and len(pin["sources"])==34,"wrong input set")
    tok=Tokenizer.from_file(str(tokenizer))
    tok.no_padding()
    tok.no_truncation()
    require(sha(tok.to_str().encode())==BACKEND,"wrong RoBERTa backend")
    docs=[]
    data=[]
    for i,f in enumerate(pin["sources"],1):
        p=Path(f["path"])
        require(p.parent==Path("AnnoCTR/text/test") and p.suffix==".txt", "text-only")
        b=(src/p).read_bytes()
        require(hashlib.sha1(f"blob {len(b)}\0".encode()+b).hexdigest()==f["sha"] and
                len(b)==f["size"],"git blob mismatch")
        s=b.decode("utf-8")
        tokens=normalize(s)
        docs.append(dict(text=s,grams10=set(shingles(tokens,10)),grams20=set(shingles(tokens,20))))
        length=len(tok.encode(s,add_special_tokens=False).ids)
        data.append(dict(report=f"A{i:02d}",source=p.name.split("_")[0],chars=len(s),
                         roberta_content_tokens=length,windows512=1+(max(0,length-510)+381)//382,
                         text_sha256=sha(b),max_shared10_with_other_report=0))
    require(len(set(d["text_sha256"] for d in data))==34,"duplicate report")
    for split,h in FROZEN.items():
        counts=check_split(rows(kit/"data"/(split+".jsonl"),h),docs)
        for d,(raw,ten,twenty) in zip(data,counts,strict=True):
            d.update({split+"_raw80":raw, split+"_norm10":ten,split+"_norm20":twenty})
    pairs=[]
    for i,j in itertools.combinations(range(len(data)),2):
        common10=len(docs[i]["grams10"] & docs[j]["grams10"])
        common20=len(docs[i]["grams20"] & docs[j]["grams20"])
        if common10:
            pairs.append(dict(report_a=data[i]["report"],report_b=data[j]["report"],
                              common10=common10,common20=common20))
            for x in (i,j):
                data[x]["max_shared10_with_other_report"]=max(common10,data[x]["max_shared10_with_other_report"])
    for d in data:
        overlap=any(d[s+"_raw80"] or d[s+"_norm10"] for s in FROZEN)
        d["review"]="CHECK_SPLIT" if overlap else ("CHECK_CLUSTER" if d["max_shared10_with_other_report"] else "CHECK_PROVENANCE")
    with (out/"external_screen.csv").open("x",newline="") as f:
        w=csv.DictWriter(f,fieldnames=data[0],lineterminator="\n")
        w.writeheader()
        w.writerows(data)
    with (out/"external_pairs.json").open("x") as f:
        json.dump(dict(scope="CANDIDATES_ONLY",label_access=False,evaluated=False,
                       upstream_commit=COMMIT,pairs=pairs),f,indent=2)
        f.write("\n")
    print("EXTERNAL_TEXT_SCREEN_COMPLETE",len(data),len(pairs))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("kit","tokenizer","src","lock","out"):
        p.add_argument("--"+arg,type=Path,required=True)
    a=p.parse_args()
    screen(a.kit,a.tokenizer,a.src,a.lock,a.out)
