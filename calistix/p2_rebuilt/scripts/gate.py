"""R1 gate. Attestations are records of human decisions, not digital signatures."""
from datetime import datetime, timezone
import math
import re
from common import (BASE, WORK, RESULTS, MODELS, SPECS, POLICY, ROLES, LABELS, TEMPLATES,
                    contents, read, save, receipt, sha, check, now, CONF)
from audit import G1_FILES, G2_FILES, ERRORS, panel, records, LENGTHS
from corpus import Pipeline, lines


def timestamp(s):
    t = datetime.fromisoformat(s)
    check(t.utcoffset() is not None and t<=datetime.now(timezone.utc),"timestamp/zone")
    return t


def g0_check(name, release):
    d = RESULTS/"g0"/name
    f = d/"g0_status.json"
    x = read(f)
    e = x["env"]
    check(x["release"]==release and x["encoder"]==name and x["phase"]=="G0" and
          x["status"]=="PASS" and x["model_id"]==SPECS[name]["model_id"] and
          e["revision"]==SPECS[name]["revision"] and e["precision"]=="fp32" and
          e["gpu"] and e["cuda"] and e["fingerprint"]==Pipeline(name).fp and
          e["transformers"]=="4.57.3" and e["tokenizers"]=="0.22.1" and
          any(k.endswith(".safetensors") for k in e["initial_files"]) and
          all(re.fullmatch("[0-9a-f]{64}",h) for h in e["initial_files"].values()) and
          x["width"]==512 and x["labels"]==43 and x["optimizer_changed"] is True and
          x["scheduler_steps"]==1 and x["padding_mask"] is True and x["reload_diff"]==0 and
          all(math.isfinite(x[k]) and x[k]>0 for k in ("loss","gradient_norm")) and
          (d/"state.pt").stat().st_size>100000000 and sha(d/"state.pt")==x["state_sha256"],
          "invalid G0 "+name)
    timestamp(x["created"])
    return sha(f)


def g0_evidence(release):
    return {n:g0_check(n,release) for n in MODELS}


def formal(release):
    g0 = g0_evidence(release)
    last = max(timestamp(read(RESULTS/"g0"/n/"g0_status.json")["created"]) for n in MODELS)
    def status(d, path, phase, files):
        x = read(d/path)
        check(x["mode"]=="FORMAL" and x["phase"]==phase and x["status"]=="PASS" and
              x["release"]==release and x["g0"]==g0 and x["files"]==receipt(d,files)
              and timestamp(x["created"])>=last, phase+" evidence")
        return x, sha(d/path)
    d = RESULTS/"g1_coverage"
    obj, g1 = status(d,"G1_status.json","G1",G1_FILES)
    last = timestamp(obj["created"])
    settings = {(n,l) for n in MODELS for l in LENGTHS[n]}
    for row in records(d/G1_FILES[0]):
        settings.remove((row["encoder"],int(row["max_length"])))
        check(row["gold_mentions"]==row["sliding_full_exact"]=="5359","G1 coverage")
    check(not settings and obj["settings"]==7 and obj["gold_per_setting"]==5359,"G1 grid")
    refs, g2 = panel(), {}
    for n in MODELS:
        d = RESULTS/"g2_alignment"/n
        x,g2[n] = status(d,"G2_report.json","G2",G2_FILES)
        check(x["encoder"]==n and x["policy"]==POLICY[n] and x["sample"]==120
              and x["mentions"]==34271,"G2 scope")
        scores = list(records(d/G2_FILES[1]))
        check([row["split"] for row in scores]==["train","dev"],"splits")
        for row in scores:
            split = row["split"]
            check(row["encoder"]==n and row["policy"]==POLICY[n] and
                  int(row["rows"])==int(row["exact_rows"])==CONF["data"][split+"_records"]
                  and int(row["mentions"])==CONF["data"][split+"_spans"]
                  and all(int(row[k])==0 for k in ERRORS), "G2 counts")
        trace = list(lines(d/G2_FILES[0]))
        check(len(trace)==120 and {(v["key"],*v["gold"]):v["sample_id"] for v in trace}==refs
              and all(any(w["window"]==v["owner"] and w["tokens"] for w in v["windows"])
                      for v in trace), "panel traces")
    return dict(G0=g0,G1=g1,G2=g2)


def blank():
    return {r:dict(name="",timestamp="") for r in ROLES}


def template(name, release):
    fields = dict(status="PENDING",release=release,attestations=blank(),document=name,
                  protocol=CONF["protocol_version"],implementation="P2-R1_RECONSTRUCTED")
    if name.startswith("TEAM_"):
        return dict(**fields,offset_policy=POLICY,adopt_replacement=False)
    return dict(**fields,key_labels=LABELS)


def init():
    release = contents()
    for name in TEMPLATES:
        path = WORK/"governance"/name
        if not path.exists():
            save(path,template(name,release))
        check(read(path)["release"]==release,"use new work directory")
    print("Governance folder:", WORK/"governance")


def attestations(x, earliest=None):
    a = x["attestations"]
    check(set(a)==set(ROLES),"three required roles")
    names = {}
    for role in ROLES:
        entry = a[role]
        name = " ".join(entry["name"].casefold().split())
        check(len(name)>=3 and sum(ch.isalpha() for ch in name)>=3 and name not in
              {"tbd","none","pending","unknown","test","placeholder",*ROLES} and
              not re.search(r"\b(agent|bot|ai|person\s*\d|người\s*\d)\b",name),"human names")
        t = timestamp(entry["timestamp"])
        check(earliest is None or t>=earliest,"premature signoff")
        names[role] = name
    check(len(set(names.values()))==3,"three distinct people")
    return names


def governance(release):
    hashes, people, times = {}, None, []
    for name,required in TEMPLATES.items():
        f = WORK/"governance"/name
        x = read(f)
        expected = template(name,release)
        expected.update(status=required,attestations=x["attestations"])
        if "adopt_replacement" in expected:
            expected["adopt_replacement"] = True
        check(x==expected, name+" requires "+required+" for R1")
        group = attestations(x)
        check(people is None or people==group,"inconsistent approvers")
        people = group
        times.extend(timestamp(a["timestamp"]) for a in x["attestations"].values())
        hashes[name] = sha(f)
    return hashes,people,max(times)


def prepare():
    release = contents()
    hashes,_,_ = governance(release)
    proof = formal(release)
    path = RESULTS/"gate_approval.json"
    save(path,dict(status="PENDING",release=release,governance=hashes,evidence=proof,
                   attestations=blank(),prepared=now(),accept_g2=False))
    print("PENDING:",path)


def authorize():
    release = contents()
    hashes,people,last = governance(release)
    proof = formal(release)
    path = RESULTS/"gate_approval.json"
    x = read(path)
    check(x["status"]=="GO" and x["accept_g2"] is True and x["release"]==release
          and x["governance"]==hashes and x["evidence"]==proof,"G3 evidence/approval")
    ready = timestamp(x["prepared"])
    check(ready>=last and all(ready>=timestamp(read(RESULTS/"g2_alignment"/n/
          "G2_report.json")["created"]) for n in MODELS),"approval chronology")
    check(attestations(x, ready)==people,"G3 reviewers")
    return dict(release=release,approval=sha(path))
