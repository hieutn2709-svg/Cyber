"""Build the reproducible private ZIP from the committed manifest (no re-pinning)."""
from common import (ROOT, INPUTS, BASE, MANIFEST, PROTOCOL, SAMPLE, MATRIX,
                    SPECS, E0, contents, sha, check, read, validate_inputs)
import csv
import zipfile
from pathlib import Path

PARITY = BASE/"E0_CONFIG_PARITY_CHECK.csv"


def matrix():
    return [dict(experiment_id=k,model_id=SPECS[n]["model_id"],revision=SPECS[n]["revision"],
                 seed=s,**{a:v for a,v in E0.items() if a not in ("runs","seeds")})
            for k,(n,s) in MATRIX.items()]


def check_parity():
    with PARITY.open(encoding="utf8") as f:
        expected = list(csv.DictReader(f))
    check(expected==[{k:str(v) for k,v in row.items()} for row in matrix()],"E0 parity")


def source_files():
    c = ROOT/"calistix"
    sources = [PROTOCOL,SAMPLE,PARITY,BASE/"requirements.txt",BASE/"README.md",
               *sorted((BASE/"scripts").glob("*.py")),BASE/"scripts/run_e0_9runs.sh"]
    sources += [c/"scripts"/(n+".py") for n in ("preflight_offsets","bert_shadow","window_dev",
        "reconcile_backup","check_window_labels","boundary_controls","overlap_screen","screen_reports")]
    sources += list((c/"vendor/p3/p3_integration/vendor").glob("*.py"))
    sources += list((c/"reports/2026-12-13").glob("*_preflight.json"))
    return sorted(p.relative_to(ROOT).as_posix() for p in sources)


def build(out):
    contents()
    validate_inputs()
    check_parity()
    manifest = read(MANIFEST)
    check(sorted(manifest["source"])==source_files(),"unexpected source list")
    with zipfile.ZipFile(out,"x",compression=zipfile.ZIP_DEFLATED) as z:
        for root, files in [(ROOT,manifest["source"]),(INPUTS,manifest["private"]),
                            (ROOT,[MANIFEST.relative_to(ROOT).as_posix()])]:
            for path in sorted(files):
                entry = zipfile.ZipInfo(path,date_time=(2026,12,17,0,0,0))
                entry.external_attr = (0o100755 if path.endswith(".sh") else 0o100644)<<16
                z.writestr(entry,(root/path).read_bytes(),compress_type=zipfile.ZIP_DEFLATED)
    print(out,sha(out))


if __name__=="__main__":
    build(Path("CaliSTIX_P2_R1_20261217.zip"))
