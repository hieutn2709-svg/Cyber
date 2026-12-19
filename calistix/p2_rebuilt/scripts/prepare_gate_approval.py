from gate import prepare

if __name__=="__main__":
    try:
        prepare()
    except Exception as exc:
        raise SystemExit("NO_GO: "+str(exc))
