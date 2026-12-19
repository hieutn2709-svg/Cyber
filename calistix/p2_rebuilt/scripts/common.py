"""P2-R1: immutable source and input boundary; private outputs live elsewhere."""
from datetime import datetime, timezone
from pathlib import Path
import csv
import hashlib
import json
import os
import sys
import tempfile

BASE = Path(__file__).resolve().parents[1]
ROOT = BASE.parents[1]
INPUTS = Path(os.environ.get("P2_INPUTS", ROOT)).resolve()
KIT, ARCHIVE = INPUTS/"kit", INPUTS/"archive"
WORK = Path(os.environ.get("P2_WORK", BASE/"work")).resolve()
RESULTS = WORK/"results"
MANIFEST = BASE/"package_manifest.json"
SAMPLE = ROOT/"calistix/reports/2026-12-16/review120.csv"
PROTOCOL = ROOT/"calistix/vendor/p3/configs/transformer_protocol.json"
MODELS = ("roberta", "bert", "securebert")
POLICY = dict(roberta="raw", bert="outer_control_projection", securebert="trim_mask_space")
ROLES = ["person1_lead", "person2_transformer", "person3_interface"]
LABELS = ["threat-actor","identity","attack-pattern","vulnerability","malware","tool","file","indicator"]
TEMPLATES = {"TEAM_PROTOCOL_LOCK_v1.1.json":"SIGNED", "key_labels_approval_v1.1.json":"APPROVED"}
sys.path.insert(0, str(ROOT/"calistix/scripts"))


def check(ok, detail):
    if not ok:
        raise ValueError(str(detail))


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def save(p, data, *, replace=False):
    p.parent.mkdir(exist_ok=True, parents=True)
    raw = json.dumps(data, ensure_ascii=False, allow_nan=False, sort_keys=True, indent=2)+"\n"
    if not replace:
        with p.open("x", encoding="utf8") as f:
            f.write(raw)
        return
    with tempfile.NamedTemporaryFile(mode="w", dir=p.parent, delete=False, encoding="utf8") as f:
        f.write(raw)
    os.replace(f.name, p)


def table(p, rows):
    with p.open("x", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def contents():
    m = read(MANIFEST)
    for root, kind in [(ROOT,"source"), (INPUTS,"private")]:
        for name, expected in m[kind].items():
            p = root/name
            check(p.resolve().is_relative_to(root) and sha(p) == expected, "SHA256: "+name)
    return sha(MANIFEST)


def protocol():
    check(sha(PROTOCOL) == "956c7e41cf6fc7d157ca6c7b44bf4edf5b40790eb9260b2060fe9381acde22ba",
          "v1.1 protocol drift")
    return read(PROTOCOL)


CONF = protocol()
E0 = CONF["E0"]
SPECS = {v["name"]: v for v in CONF["models"]}
MATRIX = {f"E0_{name}_S{seed}": (name, seed) for name in MODELS for seed in E0["seeds"]}


def validate_inputs():
    from preflight_offsets import FILES, MODELS as pins
    check(list(SPECS) == list(MODELS) and len(MATRIX) == E0["runs"] == 9, "matrix")
    for name, spec in SPECS.items():
        check(pins[name] == [spec["model_id"], spec["revision"]], "revision")
    for path, digest in FILES.items():
        check(sha(KIT/path) == digest, path)
    check(sha(KIT/CONF["evaluator"]["path"]) == CONF["evaluator"]["sha256"], "evaluator")
    sys.path.insert(0, str(KIT/"evaluator"))
    labels = read(KIT/"configs/labels.json")
    check(len(set(labels)) == len(labels) == 21 and set(LABELS) <= set(labels), "labels")
    return ["O"]+[tag+label for label in labels for tag in ("B-","I-")]


def receipt(folder, files):
    return {name: sha(folder/name) for name in sorted(files)}
