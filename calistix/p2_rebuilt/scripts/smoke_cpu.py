"""Functional fixture only. This small NumPy head is not one of the encoders."""
import json
import tempfile
from pathlib import Path
import numpy as np
from common import WORK, MODELS, check, contents, save, sha
from corpus import Pipeline, dataset


def exercise(p, train, dev, tmp):
    samples = p.training(train)
    x, y = np.array([(tok%4096, tag) for ids,tags in samples for tok,tag in zip(ids,tags)
                     if tag != -100],dtype=int).T
    # A hashed token -> logits lookup; no pretrained representation is involved.
    head = np.zeros((4096,len(p.tags)))
    def loss():
        v = head[x]
        return float(np.mean(np.logaddexp.reduce(v,axis=1)-v[np.arange(len(x)),y]))
    before = loss()
    for i in range(0,len(x),128):
        xx, yy = x[i:i+128], y[i:i+128]
        v = head[xx]
        prob = np.exp(v-v.max(axis=1, keepdims=True))
        prob /= prob.sum(axis=1,keepdims=True)
        prob[np.arange(len(yy)), yy] -= 1
        np.add.at(head,xx,-0.05*prob)
    check(loss() < before, "softmax step")
    def predict(batch):
        return [head[np.asarray(ids)%4096].argmax(axis=-1).tolist() for ids in batch]
    first = p.evaluate(dev,predict)
    path = tmp/(p.name+".npy")
    np.save(path,head)
    digest = sha(path)
    head = np.load(path,allow_pickle=False)
    second = p.evaluate(dev,predict)
    check(first == second and sha(path)==digest,"reload")
    check(second[0]["tp"]+second[0]["fn"]==sum(len(r["entities"]) for r in dev),"gold")
    multi = sum(len(p.windows(r["text"])[1])>1 for r in dev)
    check(multi>0, "fixture needs overflow")
    return dict(tokenizer=p.name, train_windows=len(samples), dev_sentences=len(dev),
                multi_window_dev=multi, loss_decreased=True, identical_after_reload=True,
                evaluator_counts_valid=True)


def run():
    release = contents()
    train, dev = dataset("train")[:96], dataset("dev")
    subset = sorted(dev,key=lambda r:len(r["text"]),reverse=True)[:5]+[
        r for r in dev if len(r["text"])<250][:19]
    with tempfile.TemporaryDirectory() as tmp:
        tests = [exercise(Pipeline(n),train,subset,Path(tmp)) for n in MODELS]
    result = dict(release=release,fixture="NUMPY_HASH_SOFTMAX_ONLY",encoders_loaded=False,
                  research_metrics=False,checks=tests,status="PASS")
    save(WORK/"smoke_cpu.json",result,replace=True)
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    run()
