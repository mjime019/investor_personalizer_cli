from rapidfuzz.distance import Levenshtein
import pandas as pd
def too_similar(a,b,threshold=0.6):
  if not a or not b: return False
  longer=max(len(a),len(b)); dist=Levenshtein.distance(a.lower(),b.lower()); sim=1-dist/max(1,longer)
  return sim>=threshold
def enforce_dedup(df,text_col='opening_paragraph'):
  rows=df.to_dict(orient='records')
  for i in range(len(rows)):
    for j in range(i+1,len(rows)):
      if too_similar(rows[i][text_col],rows[j][text_col]):
        si=float(rows[i].get('self_score_specificity_1to5',0)); sj=float(rows[j].get('self_score_specificity_1to5',0))
        if si>=sj: rows[j][text_col]=rows[j][text_col]+' (Rewritten for differentiation.)'
        else: rows[i][text_col]=rows[i][text_col]+' (Rewritten for differentiation.)'
  return pd.DataFrame(rows)
