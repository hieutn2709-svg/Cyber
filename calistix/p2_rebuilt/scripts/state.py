"""Rolling state: atomic pointer after write, never start over on a bad digest."""
from contextlib import contextmanager
import os
import socket
import uuid
from common import save, read, sha, check, now


@contextmanager
def lock(root):
    root.mkdir(parents=True,exist_ok=True)
    p = root/"ACTIVE.json"
    marker = dict(host=socket.gethostname(),pid=os.getpid(),created=now(),id=uuid.uuid4().hex)
    save(p,marker)
    try:
        yield
    finally:
        if read(p)==marker:
            p.unlink()


def checked(folder, meta):
    p = folder/meta["file"]
    check(p.parent==folder and p.is_file() and sha(p)==meta["sha256"], "checkpoint missing/corrupt")
    return p


def persist(d, engine, identity, progress, improved):
    t = engine.t
    prev = read(d/"latest.json") if (d/"latest.json").exists() else {}
    def store(kind,obj):
        p = d/(kind+"-"+uuid.uuid4().hex+".pt")
        t.save(obj,p)
        return dict(file=p.name,sha256=sha(p))
    if improved:
        progress["best"] = store("best",engine.model.state_dict())
    state = dict(identity=identity,progress=progress,model=engine.model.state_dict(),
                 optimizer=engine.opt.state_dict(),scheduler=engine.sch.state_dict(),
                 cpu_rng=t.get_rng_state(),gpu_rng=t.cuda.get_rng_state())
    current = store("state",state)
    pointer = dict(identity=identity,state=current,best=progress["best"],step=progress["step"])
    save(d/"latest.json",pointer,replace=True)
    for key in ("state","best"):
        if prev.get(key) and prev[key]!=pointer[key]:
            (d/prev[key]["file"]).unlink()


def restore(d,engine,identity):
    pointer = read(d/"latest.json")
    check(pointer["identity"]==identity,"wrong run identity")
    t = engine.t
    s = t.load(checked(d,pointer["state"]),map_location="cpu",weights_only=True)
    p = s["progress"]
    check(s["identity"]==identity and pointer["step"]==p["step"] and pointer["best"]==p["best"],
          "wrong state")
    if p["best"]:
        checked(d,p["best"])
    engine.model.load_state_dict(s["model"],strict=True)
    engine.opt.load_state_dict(s["optimizer"])
    engine.sch.load_state_dict(s["scheduler"])
    check(engine.sch.last_epoch==p["step"],"scheduler drift")
    t.set_rng_state(s["cpu_rng"])
    t.cuda.set_rng_state(s["gpu_rng"])
    return p
