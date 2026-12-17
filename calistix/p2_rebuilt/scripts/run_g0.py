"""One FP32 update/model, forced padding, checkpoint round trip, no dev scores."""
import gc
from common import MODELS, RESULTS, contents, check, save, sha, now, SPECS
from corpus import Pipeline, dataset
from engine import Engine


def probe(name, release, train):
    from gate import g0_check
    d = RESULTS/"g0"/name
    if (d/"g0_status.json").exists():
        g0_check(name,release)
        print(name,"existing G0 verified")
        return
    p = Pipeline(name)
    engine = Engine(p,1,2,0)
    t = engine.t
    d.mkdir(parents=True)
    batch = p.training(sorted(train,key=lambda r:len(r["text"]),reverse=True)[:1])[:1]
    batch += p.training([next(r for r in train if 0<len(r["text"])<120 and r["entities"])])[:1]
    ids = [x for x,y in batch]
    check(len(ids[0])==512 and len(ids[1])<512,"G0 padding fixture")
    before = engine.model.classifier.weight.detach().clone()
    loss,norm = engine.update(batch,width=512)
    check(not t.equal(before,engine.model.classifier.weight) and engine.sch.last_epoch==1,"no update")
    expected = engine.logits(ids,512)
    weights = d/"state.pt"
    t.save(engine.model.state_dict(),weights)
    digest = sha(weights)
    with t.no_grad():
        engine.model.classifier.weight.zero_()
    engine.model.load_state_dict(t.load(weights,map_location="cpu",weights_only=True),strict=True)
    diff = (expected-engine.logits(ids,512)).abs().max().item()
    check(diff==0 and digest==sha(weights),"reload")
    save(d/"g0_status.json",dict(phase="G0",release=release,status="PASS",encoder=name,
        model_id=SPECS[name]["model_id"],created=now(),env=engine.meta,loss=loss,
        gradient_norm=norm,optimizer_changed=True,scheduler_steps=1,padding_mask=True,
        width=512,labels=43,reload_diff=diff,state_sha256=digest))
    print(name,"G0 CUDA PASS",flush=True)


if __name__=="__main__":
    release = contents()
    train = dataset("train")
    for name in MODELS:
        probe(name,release,train)
        gc.collect()
