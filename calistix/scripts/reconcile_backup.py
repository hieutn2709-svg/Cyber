"""Offline diagnostics for the authorized November backup. No fitting or gate writes."""
import argparse
import csv
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path

import tokenizers
from preflight_offsets import MODELS, FILES, verify_vendor
from bert_shadow import projection

HERE = Path(__file__).resolve().parents[1]
PRIOR = HERE / "reports/2026-12-13"
verify_vendor(HERE / "vendor/p3/p3_integration")
from vendor import aligner_research as align, decoder_roberta, decoder_securebert, bio_offsets
from vendor.effective_offset_trim import effective_offset_trim
from vendor.dual_offset_contract import prove_dual, RAW, TRIM

LENGTHS = {"roberta": [256, 512], "bert": [256, 512], "securebert": [256, 512, 1024]}
DECODERS = {"roberta": decoder_roberta, "bert": bio_offsets, "securebert": decoder_securebert}


def require(val, msg):
    if not val:
        raise ValueError(msg)


def read(p):
    return json.loads(p.read_text("utf-8-sig"))


def records(p):
    with p.open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def lines(p):
    with p.open(encoding="utf8") as f:
        for line in f:
            yield json.loads(line)


def write(p, obj):
    with p.open("x", encoding="utf8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.write("\n")


def table(p, rows):
    with p.open("x", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def digest(t):
    return hashlib.sha256(t.encode()).hexdigest()


def key(row):
    return f"{row['source']}:{row['sent_id']}"


def verify(root, name):
    initial, rev = MODELS[name]
    tag = name[0]
    smoke, cp, hist = [root / (k + tag) for k in ("g0", "ck", "g2")]
    meta = read(smoke / "g0_status.json")
    manifest = read(smoke / "revision_sha_manifest.json")
    report = read(hist / "G2_report.json")
    g1 = read(root / "g1/G1_status.json")
    token = next(x for x in read(root / "g1/tokenizer_manifest.json") if x["encoder"] == name)
    require(token["model_id"] == report["model_id"] == initial, "model")
    require(token["pinned_revision"] == token["resolved_revision"] == report["resolved_revision"]
            == report["requested_revision"] == manifest["revision"] == rev, "revision")
    require(all(meta[k] == rev for k in ("requested_revision", "resolved_tokenizer_revision",
            "resolved_config_revision", "resolved_model_revision")), "G0 revisions")
    require(meta["cuda_available"] and meta["gpu_name"] == "Tesla T4" and
            meta["precision"] == "fp32" and meta["requested_length"] == 512
            and meta["num_labels"] == 43 and math.isfinite(meta["finite_loss"])
            and meta["all_gradients_finite"] and meta["optimizer_parameter_changed"]
            and meta["scheduler_steps"] == 1 and meta["special_and_padding_mask_minus_100"]
            and meta["status"] == meta["save_reload"] == "PASS"
            and meta["reload_max_abs_logit_diff"] == 0, "G0 fields")
    require(meta["checkpoint_sha256"] == manifest["checkpoint_sha256"], "checkpoint list")
    weights = read(root / "drive_weights.json")[tag]
    for f, h in meta["checkpoint_sha256"].items():
        require(Path(f).name == f and (weights if f == "model.safetensors" else sha(cp/f)) == h, f)
    require(meta["model_config_sha256"] == manifest["model_config_sha256"] ==
            report["g0_model_config_sha256"], "config")
    require(meta["tokenizer_sha256"] == token["tokenizer_sha256"] ==
            report["tokenizer_file_sha256"] == manifest["tokenizer_file_sha256"], "tokenizer")
    require(g1["status"] == "PASS" and g1["dev_sha256"] == FILES["data/dev.jsonl"]
            and sha(root/"g1/g1_coverage_summary.csv") == g1["summary_sha256"], "G1 input")
    require(report["offset_policy_source_sha256"] == g1["offset_policy_source_sha256"]
            == token["offset_policy_source_sha256"], "offset policy")
    for split in ("train", "dev"):
        require(report[split+"_sha256"] == FILES[f"data/{split}.jsonl"], "dataset")
    hashes = (hist/"SHA256SUMS").read_text().splitlines()
    require(len(hashes) == 7, "incomplete G2")
    for line in hashes:
        h, f = line.split()
        require(Path(f).name == f and sha(hist/f) == h, "archive checksum "+f)
    tok = tokenizers.Tokenizer.from_file(str(cp/"tokenizer.json"))
    tok.no_padding()
    tok.no_truncation()
    fp = digest(tok.to_str())
    prior = read(PRIOR/(name+"_preflight.json"))
    require(fp == prior["backend_serialization_sha256"] and
            tokenizers.__version__ == prior["tokenizers"] == meta["tokenizers"], "backend")
    return tok, fp, dict(encoder=name, revision=rev, gpu=meta["gpu_name"], recorded_G0=meta["status"],
                         training_run=False, recorded_precision=meta["precision"],
                         recorded_reload_diff=meta["reload_max_abs_logit_diff"],
                         drive_checkpoint_sha256=weights, tokenizer_fingerprint=fp,
                         verified_G2_files=len(hashes), archived_G2_status=report["status"])


def prepare(enc, text, trim, fp, wi=None):
    raw = enc.offsets
    rec = dict(input_ids=enc.ids, raw_offset_mapping=raw,
               offset_mapping=effective_offset_trim(text, raw) if trim else raw,
               special_tokens_mask=enc.special_tokens_mask, attention_mask=enc.attention_mask,
               text_sha256=digest(text), tokenizer_fingerprint=fp)
    if wi is None:
        return dict(rec, truncation_side="right", special_count=2)
    return dict(rec, window_id=wi)


def encode(tok, text, limit, trim, fp):
    tok.no_truncation()
    ref = prepare(tok.encode(text), text, trim, fp)
    tok.enable_truncation(max_length=limit, stride=128, direction="right")
    first = tok.encode(text)
    windows = [prepare(v, text, trim, fp, i) for i, v in enumerate([first] + first.overflowing)]
    # Check every position against the full untruncated sequence, even with duplicate offsets.
    for i, w in enumerate(windows):
        start = i*(limit-2-128)+1
        for field in ("input_ids", "raw_offset_mapping", "offset_mapping"):
            require(w[field][1:-1] == ref[field][start:-1][:limit-2], ("ordinal drift", field))
    require(sum(len(w["input_ids"])-2 for w in windows) - (len(windows)-1)*128
            == len(ref["input_ids"])-2, "window coverage")
    return ref, windows

def check_gold(v, row, prefix="gold_"):
    k = int(v["mention_index"])
    a, b, label = row["entities"][k]
    require(key(row) == v["sentence_key"] and (a,b,label) ==
            (int(v[prefix+"start"]),int(v[prefix+"end"]),v[prefix+"label"])
            and v["gold_text" if prefix else "mention"] == row["text"][a:b], "Gold mismatch")
    return k


def coverage(root, name, dev, tok, fp):
    path = root/"g1"
    old = {}
    for v in records(path/"g1_coverage_detail.csv"):
        if v["encoder"] != name:
            continue
        idx = int(v["row_index"])
        mention = check_gold(v, dev[idx], "")
        ident = int(v["max_length"]), idx, mention
        require(ident not in old, "G1 duplication")
        old[ident] = v
    counts = defaultdict(Counter)
    stat_keys = ("gold_mentions", "prefix_full", "sliding_full", "sliding_full_exact",
                 "prefix_no_overlap", "fragment_only", "window_boundary_mismatch")
    for limit in LENGTHS[name]:
        for idx, row in enumerate(dev):
            ref, ws = encode(tok, row["text"], limit, name=="securebert", fp)
            for ei, (a,b,label) in enumerate(row["entities"]):
                src = old.pop((limit,idx,ei))
                s = align.analyze_entity(ws,a,b)
                prefix = s["states"][0]["status"]
                full, exact = len(s["full_window_ids"]), len(s["exact_window_ids"])
                cuts = Counter(x["status"] for x in s["states"])
                fragment = sum(cuts[x] for x in ("CUT_AT_START","CUT_AT_END","CUT_BOTH"))
                slide = "FULL" if full else "FRAGMENT_ONLY" if fragment else "NO_TOKEN_OVERLAP"
                require(prefix == src["prefix_status"] and slide == src["sliding_status"]
                        and str(bool(exact)) == src["window_boundary_exact"] and
                        full == int(src["full_windows"]) and fragment == int(src["fragment_windows"])
                        and all(cuts[c] == int(src["window_"+k]) for c,k in
                                [("CUT_AT_START","cut_at_start"),("CUT_AT_END","cut_at_end"),
                                 ("CUT_BOTH","cut_both"),("NO_TOKEN_OVERLAP","no_overlap")]),
                        (name,limit,idx,ei,prefix,slide))
                band = "<10" if b-a<10 else "10-39" if b-a<40 else "40+"
                groups = [("summary","all"), ("label",label), ("length",band)]
                groups.extend(("feature",f) for f in src["features"].split(","))
                for g, val in groups:
                    counts[(limit,g,val)].update(dict(zip(stat_keys,
                        (1,prefix=="FULL",bool(full),bool(exact),prefix=="NO_TOKEN_OVERLAP",
                         slide=="FRAGMENT_ONLY",bool(full and not exact)))))
    require(not old, "extra G1 entries")
    results = []
    for group, field in (("summary",None),("label","label"),("length","length_band"),("feature","feature")):
        fname = "g1_coverage_summary.csv" if not field else f"g1_per_{group}.csv"
        for v in records(path/fname):
            if v["encoder"] != name:
                continue
            limit = int(v["max_length"])
            k = limit, group, v[field] if field else "all"
            values = counts.pop(k)
            require(all(int(v[j])==values[j] for j in stat_keys), ("aggregate mismatch",k))
            if not field:
                require(values["gold_mentions"] == 5359, k)
            results.append(dict(encoder=name,limit=limit,group=group,stratum=k[-1],**values))
    require(not counts, "unmatched G1")
    return results


def check_window(t, w, name, label2id, text):
    require(t["encoder"] == name and t["revision"] == MODELS[name][1] and
            t["model_predictions"] is None and not t["conflicts"], "wrong trace")
    for f in ("input_ids","attention_mask","special_tokens_mask","offset_mapping","raw_offset_mapping"):
        expected = [list(p) for p in w[f]] if f.endswith("mapping") else w[f]
        require(t[f] == expected, (name,t["sentence_key"],t["window_id"],f))
    require(t["bio_label_ids"] == w["labels"] == [label2id.get(x,x) for x in t["bio_labels"]],
            ("BIO",name,t["sentence_key"],t["window_id"]))
    decoded = DECODERS[name].decode_bio_spans(w["offset_mapping"], t["bio_labels"],
                        w["attention_mask"], w["special_tokens_mask"],source_text=text,
                        require_source_text=True)
    return set(decoded) == set(map(tuple,t["decoded_gold_spans"]))


def event_trace(proof, ws, event, row, name, split):
    sides = [[z for z in proof["mapped"] if z["effective_offset"]==event[k]]
             for k in ("left","right")]
    l, r = [set(u["window_id"] for u in side) for side in sides]
    ords = [sorted({u["global_ordinal"] for u in side}) for side in sides]
    require(l and r and not set(ords[0]) & set(ords[1]), "ordinal overlap")
    start = min(event["left"][0], event["right"][0])
    end = max(event["left"][1], event["right"][1])
    labels = [c for a,b,c in row["entities"] if a<end and b>start]
    return dict(encoder=name,split=split,sentence_key=key(row),windows=len(ws),
                left=event["left"],right=event["right"],ordinals=ords,
                shared_windows=sorted(l&r),affected_labels=labels)


def replay(root, name, data, tok, fp, labels, out):
    path = root/("g2"+name[0])
    report = read(path/"G2_report.json")
    prev = read(PRIOR/(name+"_preflight.json"))
    decoder = DECODERS[name].decode_bio_spans
    trace = {(t["row_index"],t["window_id"]): t for t in lines(path/"g2_token_tag_trace.jsonl")}
    ntrace = len(trace)
    require(ntrace==report["trace_window_count"], "trace count")
    sample = list(records(path/"g2_alignment_summary.csv"))
    sampled = {(int(t["row_index"]),int(t["mention_index"])): t for t in sample}
    require(len(sample)==len(sampled)==120 and len({t["gold_label"] for t in sample})==21,"sample")
    ids = {int(t["row_index"]) for t in sample}
    baseline = {}
    for v in records(path/"g2_full_gold_representability.csv"):
        split, idx = v["split"], int(v["row_index"])
        mid = check_gold(v, data[split][idx])
        require((split,idx,mid) not in baseline,"duplicate G2 row")
        baseline[split,idx,mid] = v
    require(len(baseline)==34271,"G2 count")
    target = list(lines(next((root/"target").glob(f"G2_TARGETED_{name}_*.jsonl"))))
    cases = {(v["case"]["split"],int(v["case"]["row_index"]),int(v["case"]["mention_index"])):v
             for v in target}
    events, fixes, panel = [], [], []
    tallies = Counter()
    trim = name=="securebert"
    for split, rows in data.items():
        c = Counter(before=0,after=0,shadow=0,legacy_offset_events=0,
                    raw_detector_events=0,archive_view_events=0,offset_changes=0,
                    bio_changes=0,archive_view_new_decoder=0)
        for idx, row in enumerate(rows):
            text = row["text"]
            ref, ws = encode(tok,text,512,trim,fp)
            require(len(ws)>=1, "windows")
            items, ledger, conflicts = align.assign_labels(ws,row["entities"],labels,
                                              source_text=text,decoder=decoder)
            require(not conflicts,"label collision")
            c.update(rows=1,gold=len(ledger),windows=len(ws))
            legacy = align.find_inconsistent_overlap_offsets(ws)
            archived = items
            alternate = ledger
            if trim:
                # In the archived SecureBERT traces a pure space is a masked zero-width
                # token. Reconstruct this separately; never relabel a mismatch as parity.
                raw = [dict(w,offset_mapping=w["raw_offset_mapping"]) for w in ws]
                old_ws = [dict(w, offset_mapping=[(b,b) if text[a:b].isspace() else (a,b)
                          for a,b in w["offset_mapping"]]) for w in ws]
                c["raw_detector_events"] += len(align.find_inconsistent_overlap_offsets(raw))
                c["archive_view_events"] += len(align.find_inconsistent_overlap_offsets(old_ws))
                n = sum(x!=y for w,z in zip(ws,old_ws,strict=True)
                        for x,y in zip(w["offset_mapping"],z["offset_mapping"],strict=True))
                c["offset_changes"] += n
                if n:
                    archived,alternate,old_col=align.assign_labels(old_ws,row["entities"],labels,
                                                    source_text=text,decoder=decoder)
                    require(not old_col, "legacy collision")
                    c["bio_changes"] += sum(x!=y for w,z in zip(items,archived,strict=True)
                                            for x,y in zip(w["labels"],z["labels"],strict=True))
            else:
                c.update(raw_detector_events=len(legacy),archive_view_events=len(legacy))
            if legacy or len(ws)>1 or (split=="dev" and idx in ids):
                proof = prove_dual(text,ws,ref,TRIM if trim else RAW,512,128)
                for ev in legacy:
                    events.append(event_trace(proof,ws,ev,row,name,split))
            c.update(legacy_offset_events=len(legacy))
            if split=="dev" and idx in ids:
                for wi, w in enumerate(archived):
                    t = trace.pop((idx,wi))
                    require(key(row)==t["sentence_key"] and t["tokenizer_sha256"]==report["tokenizer_file_sha256"],
                            "trace ID")
                    same = check_window(t,w,name,labels,text)
                    tallies["trace_offset_deltas"] += sum(x!=y for x,y in
                        zip(w["offset_mapping"],items[wi]["offset_mapping"],strict=True))
                    tallies["trace_bio_deltas"] += sum(x!=y for x,y in
                        zip(w["labels"],items[wi]["labels"],strict=True))
                    tallies["decoded_windows_changed"] += not same
                    tallies["trace_tokens"] += len(w["labels"])
                    tallies["ignored"] += w["labels"].count(-100)
            shadow = ledger
            if name=="bert":
                # Project only on the full text. Never use a window edge as a word boundary.
                off = projection(text,ref["offset_mapping"])
                if off != ref["offset_mapping"]:
                    alt = [dict(w,offset_mapping=[w["offset_mapping"][0]] +
                           off[1+i*382:1+i*382+len(w["input_ids"])-2]+[w["offset_mapping"][-1]])
                           for i,w in enumerate(ws)]
                    _, shadow, col = align.assign_labels(alt,row["entities"],labels,
                                                        source_text=text,decoder=decoder)
                    require(not col,"shadow collision")
                    tallies["changed_tokens"] += sum(a!=b for a,b in zip(off,ref["offset_mapping"],strict=True))
            for ei,e in enumerate(ledger):
                k = split,idx,ei
                old = baseline.pop(k)
                was_ok = old["reason"]=="PASS"
                now, alt_ok = e["roundtrip_pass"],shadow[ei]["roundtrip_pass"]
                c.update(before=was_ok,after=now,shadow=alt_ok)
                require(len(e["exact_window_ids"])==int(old["exact_windows_count"]) and
                        len(e["full_window_ids"])==int(old["full_windows_count"]) and
                        str(e["owner_window"] if e["owner_window"] is not None else "")==old["owner_window"],
                        ("owner",name,k))
                c["archive_view_new_decoder"] += alternate[ei]["roundtrip_pass"]
                if not was_ok:
                    v = cases.pop(k)
                    require(v["case"]==old, "target mismatch")
                    for w in v["window_records"]:
                        item = archived[w["window_id"]]
                        for a in w["tokens"]:
                            j=a["token_idx"]
                            require(item["input_ids"][j]==a["token_id"] and
                                    list(item["raw_offset_mapping"][j])==a["raw_offset"] and
                                    list(item["offset_mapping"][j])==a["effective_offset"] and
                                    item["labels"][j]==labels.get(a["bio_label"],a["bio_label"]), ("target token",k))
                    fixes.append(dict(encoder=name,split=split,sentence_key=key(row),start=e["start"],
                                      end=e["end"],label=e["label"],before=old["reason"],candidate=now,
                                      shadow=alt_ok if name=="bert" else "NA"))
                require(not was_ok or now, ("regression", k))
                if split=="dev" and (idx,ei) in sampled:
                    t=sampled.pop((idx,ei))
                    require(check_gold(t,row)==ei and e["owner_window"]==int(t["owner_window"])
                            and e["exact_window_ids"]==json.loads(t["exact_windows"])
                            and str(now)==t["roundtrip_pass"]=="True", "sample pass")
                    panel.append(dict(sample_id=int(t["sample_id"]),sample_hash=t["sample_hash"],
                                 sentence_key=key(row),start=e["start"],end=e["end"],label=e["label"],
                                 features=t["features"],owner=e["owner_window"],exact=len(e["exact_window_ids"]),
                                 fragments=t["fragment_windows"],passed=now))
        require(c["before"]==report["per_split"][split]["pass"],"legacy mismatch")
        pc = prev["splits"][split]["counts"]
        require(all(c[k]==pc[k] for k in ("rows","windows","gold","legacy_offset_events"))
                and c["after"]==pc["pass"] and c["shadow"]==c["gold"],("December counts",name,split,c,pc))
        out[split]=dict(c)
    require(not sampled and not trace and not baseline and not cases,"incomplete G2")
    out.update(trace_windows=ntrace, sample_mentions=len(panel),sample_rows=len(ids),**tallies)
    return panel,events,fixes


def main(root,kit,dest):
    for path,h in FILES.items():
        require(sha(kit/path)==h,"frozen input")
    require(sha(kit/"evaluator/tier2_eval_independent.py")==
            read(root/"hist/handover_audit.json")["evaluator"]["expected_sha256"], "evaluator")
    data = {s:list(lines(kit/"data"/(s+".jsonl"))) for s in ("train","dev")}
    labels = {t:i for i,t in enumerate(["O"]+[p+l for l in read(kit/"configs/labels.json")
                                           for p in ("B-","I-")])}
    dest.mkdir(exist_ok=False,parents=True)
    tables, meta, panels, events, fixes = [], {}, {}, [], []
    for name in LENGTHS:
        tok, fp, out = verify(root,name)
        print(name,"G0 evidence OK",flush=True)
        tables.extend(coverage(root,name,data["dev"],tok,fp))
        print(name,"G1 reproduced",flush=True)
        panel, ev, failed = replay(root,name,data,tok,fp,labels,out)
        print(name, out,flush=True)
        meta[name]=out
        panels[name]={r["sample_id"]:r for r in panel}
        events.extend(ev)
        fixes.extend(failed)
    panel=[]
    for i in range(1,121):
        item = {}
        for name, samples in panels.items():
            r=samples[i]
            for k,v in r.items():
                if k in ("owner","exact","fragments","passed"):
                    item[name+"_"+k]=v
                else:
                    require(item.setdefault(k,v)==v,"different G2 samples")
        panel.append(item)
    table(dest/"coverage.csv",tables)
    table(dest/"review120.csv",panel)
    table(dest/"historical_failures.csv",fixes)
    write(dest/"offset_events.json",events)
    write(dest/"audit.json",dict(state="OFFLINE_REPLAY_COMPLETE",G3="NO_GO",E0="NOT_RUN",
          historical_date="2026-11-17",tokenizers=tokenizers.__version__,by_encoder=meta,
          frozen=FILES, same_sample=True,manual_signoff=False,runner_sha256=sha(Path(__file__)),
          files={p.name:sha(p) for p in sorted(dest.iterdir())}))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("archive","kit","out"):
        parser.add_argument("--"+k,type=Path,required=True)
    a=parser.parse_args()
    main(a.archive,a.kit,a.out)
