import argparse,json
from pathlib import Path
from .fusion import fuse_predictions
from .spacy_adapter import SpacyAdapter
p=argparse.ArgumentParser(description='CaliSTIX P3 research demo (G3 NO-GO)');sub=p.add_subparsers(dest='command',required=True)
a=sub.add_parser('spacy');a.add_argument('--text-file',required=True);a.add_argument('--doc-id',required=True);a.add_argument('--out',required=True)
a=sub.add_parser('fuse');a.add_argument('--input',required=True);a.add_argument('--out',required=True);a.add_argument('--method',choices=['single','union','majority','comparison','conflict_reporting'],default='union');a.add_argument('--single-model');a.add_argument('--required-models',nargs='*',default=['person1_spacy','person2_transformer'])
a=sub.add_parser('decode');a.add_argument('--input',required=True);a.add_argument('--receipt',required=True);a.add_argument('--out',required=True)
args=p.parse_args()
if Path(args.out).exists():p.error('Use a fresh --out path; refusing stale results')
if args.command=='spacy':
    text=Path(args.text_file).read_bytes().decode('utf-8');pred=SpacyAdapter().predict(args.doc_id,text);result={'doc_id':args.doc_id,'text':text,'predictions':[pred]}
elif args.command=='decode':
    from .decoder import decode_windows
    x=json.loads(Path(args.input).read_text(encoding='utf-8'));result=decode_windows(receipt=args.receipt,**x)
else:
    x=json.loads(Path(args.input).read_text(encoding='utf-8'));result=fuse_predictions(x['predictions'],x['text'],doc_id=x['doc_id'],method=args.method,single_model=args.single_model,required_models=args.required_models,model_registry=x.get('model_registry'))
out=Path(args.out);out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8');print(result.get('status','REAL_INFERENCE_SAVED'))
