import pandas as pd
from pathlib import Path
REQUIRED_MIN_COLS=['batch_id','firm_name','person_name','role_title','email','website','hq_location']
def read_targets_minimal(xlsx_path:str):
  xls=pd.ExcelFile(xlsx_path)
  deal=pd.read_excel(xls,'DealContext')
  targets=pd.read_excel(xls,'Targets_Minimal')
  for c in REQUIRED_MIN_COLS:
    if c not in targets.columns: raise ValueError(f'Missing required column: {c}')
  if 'target_id' not in targets.columns: targets['target_id']=''
  return deal, targets
def write_enriched_tsv(df,out_path:str):
  Path(out_path).parent.mkdir(parents=True,exist_ok=True)
  df.to_csv(out_path,sep='\t',index=False,lineterminator='\r\n')
def write_excel(df,out_path:str,sheet_name='Sheet1'):
  Path(out_path).parent.mkdir(parents=True,exist_ok=True)
  with pd.ExcelWriter(out_path,engine='xlsxwriter') as w:
    df.to_excel(w,sheet_name=sheet_name,index=False)

def to_outlook_csv(copy_df, email_col="email", subject_col="subject_A", body_col="opening_paragraph"):
    # Returns a CSV string with columns: To, Subject, Body
    import io, csv
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["To","Subject","Body"])
    for _,r in copy_df.iterrows():
        to_ = r.get(email_col,"")
        subj = r.get(subject_col,"")
        body = r.get(body_col,"")
        # Outlook drafts often want double newlines between paragraphs
        w.writerow([to_, subj, body])
    return buf.getvalue()
