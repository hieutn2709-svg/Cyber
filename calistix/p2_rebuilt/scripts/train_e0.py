"""Nine runs in protocol order, or one named matrix entry. No ungated CLI."""
import argparse
import gc
import math
import os
import random
import statistics
import time
import uuid
from common import (MATRIX, RESULTS, E0, MODELS, check, now, save, read, sha, receipt)
from gate import authorize
from state import lock, checked, persist, restore
from corpus import Pipeline, dataset
from engine import Engine

OUT = RESULTS/"e0"


def approval():
    gate = authorize()
    check(os.environ.get("ALLOW_G3")=="YES","explicit ALLOW_G3=YES required")
    return gate


def completed(run,gate):
    d = OUT/run
    if not (d/"run_summary.json").exists():
        return None
    r = read(d/"run_summary.json")
    ident = read(d/"identity.json")
    check(r["status"]=="DEV_COMPLETE" and ident==r["identity"] and ident["experiment"]==run
          and ident["gate"]==gate and r["files"]==receipt(d,["history.json","dev_predictions.json"])
          and r["metrics"]["tp"]+r["metrics"]["fn"]==5359,"invalid results: "+run)
    checked(d,r["best"])
    return r


def train(run):
    name,seed = MATRIX[run]
    gate = approval()
    if completed(run,gate):
        print(run,"complete; verified and skipped")
        return
    d = OUT/run
    existing = d.exists()
    check(not existing or (os.environ.get("RESUME")=="YES" and (d/"latest.json").is_file()),
          "existing output: inspect runtime and checkpoint before explicit RESUME")
    p = Pipeline(name)
    samples,dev = p.training(dataset("train")),dataset("dev")
    batch = E0["batch_size"]
    per = math.ceil(len(samples)/batch)
    steps = per*E0["epochs_max"]
    engine = Engine(p,seed,steps,int(steps*0.10))
    g0 = read(RESULTS/"g0"/name/"g0_status.json")
    check(engine.meta["initial_files"]==g0["env"]["initial_files"],"G0 weights differ")
    ident = dict(experiment=run,encoder=name,seed=seed,gate=gate,env=engine.meta,
                 config=E0,policy=p.policy,tags=p.tags,steps_per_epoch=per)
    if existing:
        before = read(d/"identity.json")
        check(before==dict(**ident,run_id=before["run_id"],created=before["created"]),"run drift")
        ident = before
        progress = restore(d,engine,ident)
    else:
        d.mkdir()
        ident.update(run_id=uuid.uuid4().hex,created=now())
        save(d/"identity.json",ident)
        progress = dict(step=0,history=[],best=None,best_f1=-1.,stall=0,training_seconds=0.)
    print(run,ident["run_id"],"start step",progress["step"],flush=True)
    elapsed = progress["training_seconds"]
    start = time.monotonic()
    while progress["step"]<steps and progress["stall"]<E0["early_stopping_patience"]:
        ep, first = divmod(progress["step"],per)
        check(len(progress["history"])==ep,"epoch drift")
        order = list(range(len(samples)))
        random.Random(seed+ep).shuffle(order)
        for i in range(first,per):
            loss,_ = engine.update([samples[j] for j in order[i*batch:(i+1)*batch]])
            progress["step"] += 1
            if progress["step"]%50==0:
                print(run,progress["step"],"/",steps,"loss",loss,flush=True)
            if i+1<per and progress["step"]%500==0:
                progress["training_seconds"] = elapsed+time.monotonic()-start
                persist(d,engine,ident,progress,False)
        metrics,_ = p.evaluate(dev,engine.predict)
        f1 = metrics["micro_F1"]
        improved = f1>progress["best_f1"]
        progress["history"].append(dict(epoch=ep+1,metrics=metrics))
        if improved:
            progress.update(best_epoch=ep+1,best_f1=f1,stall=0)
        else:
            progress["stall"] += 1
        progress["training_seconds"] = elapsed+time.monotonic()-start
        persist(d,engine,ident,progress,improved)
        print(run,"dev",ep+1,f1,flush=True)
    best = checked(d,progress["best"])
    engine.model.load_state_dict(engine.t.load(best,map_location="cpu",weights_only=True),strict=True)
    scores,preds = p.evaluate(dev,engine.predict)
    check(scores==progress["history"][progress["best_epoch"]-1]["metrics"],"best reload mismatch")
    save(d/"history.json",progress["history"],replace=True)
    save(d/"dev_predictions.json",preds,replace=True)
    save(d/"run_summary.json",dict(identity=ident,status="DEV_COMPLETE",metrics=scores,
         best=progress["best"],best_epoch=progress["best_epoch"],updates=progress["step"],
         training_seconds=progress["training_seconds"],completed=now(),
         files=receipt(d,["history.json","dev_predictions.json"])))
    completed(run,gate)
    (d/read(d/"latest.json")["state"]["file"]).unlink()
    (d/"latest.json").rename(d/"retired_pointer.json")


def summarize(gate):
    results = {k:completed(k,gate) for k in MATRIX}
    if not all(results.values()):
        return
    stats = {}
    for model in MODELS:
        stats[model] = {}
        for metric in ("micro_F1","macro_F1"):
            vals = [r["metrics"][metric] for k,r in results.items() if MATRIX[k][0]==model]
            check(len(vals)==3,"three seeds")
            stats[model][metric] = dict(mean=statistics.mean(vals),sample_sd=statistics.stdev(vals))
    save(OUT/"summary.json",dict(scope="DEV_ONLY",gate=gate,by_model=stats,
         runs={k:sha(OUT/k/"run_summary.json") for k in MATRIX}),replace=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--matrix",action="store_true")
    group.add_argument("--run",choices=list(MATRIX))
    args = parser.parse_args()
    gate = approval()
    with lock(OUT):
        for name in (MATRIX if args.matrix else [args.run]):
            train(name)
            gc.collect()
        summarize(gate)
