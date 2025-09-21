import argparse, sys, pandas as pd
from pathlib import Path
from .config import Settings
from .io import read_targets_minimal, write_enriched_tsv, write_excel
from .enrich import enrich_batch
from .copywriting import write_copy
from .qc import enforce_dedup
def cmd_enrich(args):
  settings=Settings(); deal,targets=read_targets_minimal(args.input)
  sub=targets[targets['batch_id']==args.batch_id]
  if len(sub)==0: print('error\tNo rows found for',args.batch_id); sys.exit(1)
  # soft notice, no exit:
  if not settings.allow_partial_batch:
    expected=5
    if len(sub)!=expected: print('error\tBatch size mismatch: expected',expected,'rows, found',len(sub)); sys.exit(1)
  df=enrich_batch(deal,targets,args.batch_id,settings)
  Path('build').mkdir(exist_ok=True)
  write_enriched_tsv(df,args.out.replace('.xlsx','.tsv'))
  write_excel(df,args.out,sheet_name=args.batch_id)
  print('Enriched ->',args.out)
def cmd_copy(args):
  settings=Settings(); xls=pd.ExcelFile(args.input); deal=pd.read_excel(xls,'DealContext')
  if 'Enriched_Targets' in xls.sheet_names: enriched=pd.read_excel(xls,'Enriched_Targets')
  else: enriched=pd.read_excel(xls,args.batch_id)
  sub=enriched[enriched['batch_id']==args.batch_id]
  if len(sub)==0: print('error\tNo rows found for',args.batch_id); sys.exit(1)
  # soft notice, no exit:
  if not settings.allow_partial_batch:
    expected=5
    if len(sub)!=expected: print('error\tBatch size mismatch: expected',expected,'rows, found',len(sub)); sys.exit(1)
  copy_df=write_copy(deal,sub,settings); copy_df=enforce_dedup(copy_df,'opening_paragraph')
  out=sub[['batch_id','target_id']].merge(copy_df,on='target_id',how='right')
  Path('build').mkdir(exist_ok=True)
  write_enriched_tsv(out,args.out.replace('.xlsx','.tsv'))
  write_excel(out,args.out,sheet_name=args.batch_id)
  print('Copy ->',args.out)
def cmd_run(args):
  tmp=args.out.replace('.xlsx','_tmp.xlsx')
  cmd_enrich(argparse.Namespace(input=args.input,batch_id=args.batch_id,out=tmp))
  
  # Create a combined file with DealContext and enriched data for copy step
  import pandas as pd
  from .io import write_excel
  
  # Read original DealContext
  xls_orig = pd.ExcelFile(args.input)
  deal = pd.read_excel(xls_orig, 'DealContext')
  
  # Read enriched data
  xls_enriched = pd.ExcelFile(tmp)
  enriched = pd.read_excel(xls_enriched, args.batch_id)
  
  # Create combined file
  combined_tmp = args.out.replace('.xlsx','_combined_tmp.xlsx')
  with pd.ExcelWriter(combined_tmp, engine='xlsxwriter') as writer:
    deal.to_excel(writer, sheet_name='DealContext', index=False)
    enriched.to_excel(writer, sheet_name=args.batch_id, index=False)
  
  cmd_copy(argparse.Namespace(input=combined_tmp,batch_id=args.batch_id,out=args.out))
def app():
  p=argparse.ArgumentParser('investor-personalizer'); sub=p.add_subparsers(dest='cmd')
  p1=sub.add_parser('enrich'); p1.add_argument('--in',dest='input',required=True); p1.add_argument('--batch-id',required=True); p1.add_argument('--out',required=True); p1.set_defaults(func=cmd_enrich)
  p2=sub.add_parser('copy'); p2.add_argument('--in',dest='input',required=True); p2.add_argument('--batch-id',required=True); p2.add_argument('--out',required=True); p2.set_defaults(func=cmd_copy)
  p3=sub.add_parser('run'); p3.add_argument('--in',dest='input',required=True); p3.add_argument('--batch-id',required=True); p3.add_argument('--out',required=True); p3.set_defaults(func=cmd_run)
  args=p.parse_args(); 
  if not hasattr(args,'func'): p.print_help(); sys.exit(1)
  args.func(args)
if __name__=='__main__': app()
