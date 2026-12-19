"""Frozen CaliSTIX seed-1 diagnostic: replay the pilot, then vary inference only.

Single sequence vs 256-token windows (128 content token overlap). Logits are
never pooled by character offset. Token ownership is selected without labels.
Only run on the hash-pinned export. No training, threshold tuning or E0.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import time
import zipfile

RUN = "4bf5628c94d340ebad23f5471cd761e6"
ZIP_SHA = "dbb69b9587d92542bfc2b794197e2b8d308fa4518092b806e2a3f5853095136e"
WEIGHT = "db1f3cf76b92b180ab180bdee2fceb5d96f7a61167abf119b966c678395a86ef"
ZIP = "P2_TRANSFORMER_NER_INTEGRATION_READY.zip"
LIMIT, OVERLAP = 256, 128


def check(ok, detail):
    if not ok:
        raise ValueError(detail)


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def plan(n, capacity=LIMIT-2, overlap=OVERLAP):
    """Half-open intervals and owning window per global content-token index."""
    check(n >= 0 and 0 <= overlap < capacity, "invalid dimensions")
    bounds, margin, owner = [], [-1]*n, [-1]*n
    start = 0
    while True:
        end = min(start+capacity, n)
        for i in range(start, end):
            m = min(i-start, end-1-i)
            if m > margin[i]:  # ties stay with the earlier window
                margin[i], owner[i] = m, len(bounds)
        bounds.append((start, end))
        if end == n:
            break
        start = end-overlap
    check(all(x >= 0 for x in owner), "lost content token")
    return bounds, owner


def stitch(bounds, owner, sequences):
    check(len(bounds) == len(sequences), "window count mismatch")
    result = [None]*len(owner)
    for w, ((lo, hi), seq) in enumerate(zip(bounds, sequences)):
        check(len(seq) == hi-lo, "missing tags")
        for i in range(lo, hi):
            if owner[i] == w:
                check(result[i] is None, "duplicate owner")
                result[i] = seq[i-lo]
    check(None not in result, "missing owner")
    return result


def infer(model, text, key, common):
    """No reference annotations or predictions are available to the selector."""
    full = common.encode(model.tok, text, False)
    ids = full["input_ids"]
    n = len(ids)-2
    check(ids[0] == model.tok.bos_token_id and ids[-1] == model.tok.eos_token_id
          and full["special_tokens_mask"] == [1]+[0]*n+[1]
          and full["attention_mask"] == [1]*len(ids), "unexpected special tokens")
    bounds, owners = plan(n)
    sequences = []
    for lo, hi in bounds:
        tokens = ids[:1]+ids[lo+1:hi+1]+ids[-1:]
        x = model.torch.tensor([tokens], device=model.device)
        with model.torch.inference_mode():
            scores = model.model(input_ids=x, attention_mask=model.torch.ones_like(x)).logits[0].float().cpu()
        check(tuple(scores.shape) == (len(tokens), len(common.BIO))
              and model.torch.isfinite(scores).all().item(), "invalid logits")
        sequences.append(scores[1:-1].argmax(dim=-1).tolist())
    tags = [0]+stitch(bounds, owners, sequences)+[0]
    decoded = common.decode(text, full, tags, key, model.model_id)
    return [(p["start"], p["end"], p["label"]) for p in decoded], bounds, full



def unpack(base, root):
    status, ident = [read(base/name) for name in ("STATUS.json", "RUN_IDENTITY.json")]
    check(ident["run_id"] == RUN and all(status[k] == v for k,v in ident.items()), "wrong run")
    check(status["status"] == "PILOT_INTEGRATION_READY_FOR_REVIEW" and
          status["weights_sha256"] == WEIGHT and status["metrics"]["updates"] == 3526
          and status["metrics"]["skipped_batches"] == 0, "incomplete run")
    archive = base/ZIP
    check(sha(archive) == status["zip_sha256"] == ZIP_SHA, "wrong export")
    with zipfile.ZipFile(archive) as z:
        names = z.namelist()
        check(len(names) == len(set(names)) and all(not Path(n).is_absolute() and
              ".." not in Path(n).parts for n in names), "unsafe archive")
        z.extractall(root)
    check(read(root/"RUN_IDENTITY.json") == ident and sha(root/"model/model.safetensors") == WEIGHT,
          "model identity")
    return status


def delta_audit(gold, old, new, clipped):
    g, b, w = set(gold), set(old), set(new)
    check(clipped <= g, "foreign gold")
    return Counter(gold=len(g), clipped=len(clipped), recovered=len((w-b)&clipped),
                   other_gains=len(((w-b)&g)-clipped), lost=len((b-w)&g),
                   new_fp=len((w-b)-g), removed_fp=len((b-w)-g),
                   before_tp=len(b&g), after_tp=len(w&g), before_fp=len(b-g), after_fp=len(w-g))


def run(base, dest, root):
    status = unpack(base, root)
    sys.path.insert(0, str(root))
    import common
    from transformer_ner import Predictor
    from evaluator.tier2_eval_independent import score
    import torch, transformers, tokenizers
    common.verify_manifest(root)
    common.verify_frozen()
    check(sha(root/"pilot_config.json") == status["config_sha256"], "pilot config")
    model = Predictor(root/"model", device="cuda")
    check(model.model_id == status["model_id"], "model ID")
    gold = common.read_rows("dev")
    archive = [json.loads(l) for l in (root/"DEV_PREDICTIONS.jsonl").read_text().splitlines()]
    check(len(archive) == len(gold), "dev length")
    # Dev-only, fixed policy: no checkpoint selection or fitting. Files for
    # aggregate reporting are separated from the private row-level traces.
    dest.mkdir(parents=True, exist_ok=False)
    summary = dict(scope="INFERENCE_ONLY_DEV_DIAGNOSTIC", G3="NO_GO", official_E0="NOT_RUN",
                   run_id=RUN, export_sha256=ZIP_SHA, weights_sha256=WEIGHT,
                   script_sha256=sha(Path(__file__)), model_id=model.model_id,
                   frozen=common.CFG["frozen"], gpu=torch.cuda.get_device_name(0),
                   torch=torch.__version__, transformers=transformers.__version__,
                   tokenizers=tokenizers.__version__, python=sys.version.split()[0],
                   limit=LIMIT, overlap=OVERLAP, content_capacity=LIMIT-2,
                   policy="max-context token index; earlier window wins ties; decode once")
    common.write_json(dest/"STATE.json", {"state":"RUNNING","run_id":RUN})
    baseline, sliding, long_keys, traces = [], [], set(), []
    totals, by_source, by_length = Counter(), {}, {}
    times = Counter()
    print("PINNED_EXPORT_OK", RUN, flush=True)
    for j, (r, saved) in enumerate(zip(gold, archive), 1):
        text, key, ents = r["text"], r["doc_id"], r["entities"]
        check(saved["doc_id"] == key and [tuple(x) for x in saved["entities"]] == ents, "gold drift")
        start = time.perf_counter()
        old = [(x["start"],x["end"],x["label"]) for x in model.predict(text,key)]
        times["replay_seconds"] += time.perf_counter()-start
        check(old == [tuple(x) for x in saved["predictions"]], "baseline drift: "+key)
        start = time.perf_counter()
        new, bounds, full = infer(model, text, key, common)
        times["sliding_seconds"] += time.perf_counter()-start
        if len(bounds) == 1:
            check(new == old, "single window drift: "+key)
        else:
            long_keys.add(key)
        short = common.encode(model.tok,text)
        _, _, reasons = common.alignment(text,ents,full,short)
        cut = {(d["start"],d["end"],d["label"]) for d in reasons
               if d["reason"] == "TRUNCATED_BY_MAX_LENGTH"}
        counts = delta_audit(ents,old,new,cut)
        counts.update(rows=1, windows=len(bounds), changed_rows=int(old!=new),
                      rows_with_clipped=int(bool(cut)))
        totals.update(counts)
        by_source.setdefault(key.split(":")[0],Counter()).update(counts)
        by_length.setdefault("long" if len(bounds)>1 else "short",Counter()).update(counts)
        baseline.append((key,ents,old))
        sliding.append((key,ents,new))
        traces.append(dict(doc_id=key,windows=bounds,counts=counts,predictions=new))
        if j%300 == 0:
            print("DEV_REPLAY_AND_WINDOWS", j, flush=True)
    before, after = score(baseline), score(sliding)
    check(all(before[k] == status["metrics"][k] for k in before), "metric drift")
    check(totals["clipped"] == 2462 and after["tp"]+after["fn"] == 5359
          and after["duplicate_pred_ignored"] == 0 and after["duplicate_gold_ignored"] == 0,
          "denominator/duplicate drift")
    check(after["tp"]-before["tp"] == totals["recovered"]+totals["other_gains"]-totals["lost"]
          and after["fp"]-before["fp"] == totals["new_fp"]-totals["removed_fp"], "accounting")
    groups = {}
    fields = ("tp","fp","fn","P","R","micro_F1","macro_F1")
    for name, keep in [("long", lambda k:k in long_keys), ("short", lambda k:k not in long_keys)] + [
            (s,lambda k,s=s:k.split(":")[0]==s) for s in by_source]:
        groups[name] = {}
        for policy, data in [("original",baseline),("window",sliding)]:
            m = score(x for x in data if keep(x[0]))
            groups[name][policy] = {k:m[k] for k in fields}
    trace = dest/"WINDOW_PREDICTIONS.jsonl"
    with trace.open("x",encoding="utf8") as f:
        for row in traces:
            print(json.dumps(row,ensure_ascii=False),file=f)
    summary.update(original=before, window=after, totals=totals, by_source=by_source,
                   by_length=by_length, groups=groups, times=times, exact_replay_rows=len(gold),
                   trace_sha256=sha(trace), completed_utc=datetime.now(timezone.utc).isoformat())
    common.write_json(dest/"AUDIT.json",summary)
    receipt = dict(state="DEV_WINDOW_AUDIT_COMPLETE",run_id=RUN,
                   audit_sha256=sha(dest/"AUDIT.json"),trace_sha256=sha(trace))
    common.write_json(dest/"STATE.json", receipt)
    print(json.dumps({k:after[k] for k in fields}), flush=True)
    print(json.dumps(totals), flush=True)
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit("Refusing to overwrite an existing output")
    with tempfile.TemporaryDirectory(prefix="calistix-window-") as tmp:
        run(args.pilot, args.output, Path(tmp))
