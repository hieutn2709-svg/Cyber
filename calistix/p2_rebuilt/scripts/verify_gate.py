import argparse
from common import WORK, now, save
from gate import authorize, init

if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--phase",choices=["INIT","G3"],required=True)
    args = p.parse_args()
    if args.phase=="INIT":
        init()
    else:
        try:
            verdict = dict(status="PASS",**authorize())
        except Exception as exc:
            verdict = dict(status="NO_GO",reason=str(exc))
        save(WORK/"G3_status.json",dict(checked=now(),**verdict),replace=True)
        print(verdict)
        raise SystemExit(0 if verdict["status"]=="PASS" else 2)
