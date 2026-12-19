"""Unified Tier 2 research CLI (read-only model loading; no production writes)."""
from __future__ import annotations
import argparse,hashlib,json,platform,sys
from pathlib import Path
from .contracts import ROOT,read_documents,write_jsonl,ContractError


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def ready_status():
    return {'name':'CaliSTIX Tier2 unified RESEARCH integration',
       'production':'NO_GO','g3':'NO_GO','gold_taxonomy_evaluator_modified':False,
       'person1_spacy':{'model_checkpoint_seeds':[1,42,2026],'runtime':'AVAILABLE',
                        'confidence':'UNAVAILABLE; TIER3_INTEGRATION_BLOCKED'},
       'person2_transformer':{'source_code':'AVAILABLE','legacy_pilot_predictions':'DIAGNOSTIC_ONLY',
                              'signed_trained_checkpoint':'NOT_PROVIDED',
                              'live_e0':'OPTIONAL_CHECKPOINT_REQUIRED; G3_NOT_APPROVED',
                              'live_crf_e1':'NOT_OPEN'},
       'person3_decoding':{'schema_offset_validation':'AVAILABLE',
                           'conflict_preservation':'AVAILABLE',
                           'production_ensemble':'NOT_APPROVED'},
       'independent_holdout':'BLOCKED_NOT_PROVIDED',
       'evaluator_sha256':'b7d164107b2f997772dcdf236a4a7d8182244b5842bfe1a234a062a7cee1a4a6'}


def main(argv=None):
    parser=argparse.ArgumentParser(description='CaliSTIX Tier2 unified RESEARCH pipeline')
    subs=parser.add_subparsers(dest='command',required=True)
    subs.add_parser('status')
    v=subs.add_parser('validate',help='validate raw input/prediction JSONL')
    v.add_argument('--input',required=True);v.add_argument('--predictions',action='store_true')
    a=subs.add_parser('predict')
    a.add_argument('--input',required=True,help='JSONL source/sent_id/text or sentence_key/text')
    a.add_argument('--output',required=True,help='new JSONL output, never overwrites')
    a.add_argument('--backend',choices=['spacy','transformer-e0'],default='spacy')
    a.add_argument('--seed',type=int,choices=[1,42,2026],default=1)
    a.add_argument('--spacy-windowed',action='store_true',help='research-only 2000/300 char windows; default full sentence reproduces canonical dev')
    a.add_argument('--checkpoint-dir',help='optional P2 checkpoint (backbone/tokenizer/head.pt)')
    a.add_argument('--device',default='cpu')
    a.add_argument('--max-length',type=int,default=512)
    a.add_argument('--overlap-tokens',type=int,default=128)
    e=subs.add_parser('evaluate')
    e.add_argument('--gold',required=True);e.add_argument('--predictions',required=True)
    e.add_argument('--output',help='write JSON report to a NEW file')
    e.add_argument('--synthetic-diagnostic-only',action='store_true')
    c=subs.add_parser('inspect-runb',help='recalculate each supplied legacy snapshot, diagnostic-only')
    args=parser.parse_args(argv)
    if args.command=='status':
        print(json.dumps(ready_status(),indent=2,ensure_ascii=False));return 0
    if args.command=='validate':
        rows=read_documents(Path(args.input),require_predictions=args.predictions)
        print(json.dumps({'status':'PASS','rows':len(rows),'file_sha256':sha(args.input)}));return 0
    if args.command=='predict':
        rows=read_documents(Path(args.input))
        if args.backend=='spacy':
            from .spacy_backend import SpacyAdapter
            runner=SpacyAdapter(args.seed,windowed=args.spacy_windowed)
        else:
            if not args.checkpoint_dir:
                raise ContractError('No trained P2 model shipped. --checkpoint-dir required for Transformer')
            from .transformer_backend import TransformerE0Adapter
            runner=TransformerE0Adapter(args.checkpoint_dir,args.max_length,args.overlap_tokens,args.device)
        out=[]
        for row in rows:
            res=runner.predict(row)
            res['run']['source_file_sha256']=sha(args.input)
            out.append(res)
        write_jsonl(out,args.output)
        print(json.dumps({'status':'RESEARCH_ONLY','backend':args.backend,'count':len(out),
            'output':str(args.output),'sha256':sha(args.output),'production':'NO_GO'},ensure_ascii=False))
        return 0
    if args.command=='evaluate':
        if 'testcase_50' in Path(args.gold).name and not args.synthetic_diagnostic_only:
            raise ContractError('synthetic50 is diagnostic only: add --synthetic-diagnostic-only')
        from .eval_adapter import evaluate
        res=evaluate(Path(args.gold),Path(args.predictions))
        if args.output:
            p=Path(args.output)
            if p.exists(): raise FileExistsError('refusing report overwrite')
            p.write_text(json.dumps(res,indent=2,ensure_ascii=False),encoding='utf-8')
        print(json.dumps({k:v for k,v in res.items() if k!='per_label'},indent=2,ensure_ascii=False))
        return 0
    if args.command=='inspect-runb':
        from .eval_adapter import load_canonical
        ev=load_canonical();inputdir=ROOT/'evidence/person3'
        res={}
        for f in sorted(inputdir.glob('predictions_*.jsonl')):
            rows=[json.loads(line) for line in f.read_text(encoding='utf-8').splitlines() if line.strip()]
            scores=ev.score((r['doc_id'],[(e['start'],e['end'],e['label']) for e in r['gold']],
                      [(e['start'],e['end'],e['label']) for e in r['predictions']]) for r in rows)
            res[f.name]={k:scores[k] for k in ('tp','fp','fn','micro_F1','macro_F1')}
        print(json.dumps({'status':'DIAGNOSTIC_ONLY_NOT_FOR_SELECTION','models':res},indent=2,ensure_ascii=False));return 0
    return 1

if __name__=='__main__':
    try: sys.exit(main())
    except (ValueError,RuntimeError,FileNotFoundError,FileExistsError) as e:
        print(f'FAIL_LOUD: {type(e).__name__}: {e}',file=sys.stderr)
        sys.exit(2)
