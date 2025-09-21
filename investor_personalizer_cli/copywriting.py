import pandas as pd, json, math
from jinja2 import Environment, BaseLoader
from openai import OpenAI
from .config import Settings

ENV = Environment(loader=BaseLoader())

REQUIRED_KEYS = [
    "target_id","subject_A","subject_B","opening_paragraph","alt_one_liner",
    "personalization_rationale","sources_cited"
]

def _valid_copy_row(d: dict) -> bool:
    try:
        return all(d.get(k) for k in REQUIRED_KEYS)
    except Exception:
        return False

def _sleep_backoff(i, base):
    import time
    time.sleep(base * (2 ** max(0, i-1)))

def _template_copy_row(deal, t):
    # role-aware template (advisor/issuer)
    who = f"{t.get('person_name','')} at {t.get('firm_name','')}".strip()
    fact = t.get('recent_deal_one_liner','').strip()
    link = t.get('recent_deal_link','').strip()
    why  = t.get('why_fit_oneliner','').strip()
    role = deal.get('role','advisor')
    brand = deal.get('brand','')
    issuer = deal.get('issuer_name','')

    if role == "advisor" and issuer:
        opener = f"{who}, we're reaching out on behalf of {issuer}. {fact} — source: {link}. {why}"
    else:
        opener = f"{who}, we're reaching out from {brand}. {fact} — source: {link}. {why}"

    opener = opener.strip()
    opener = opener if len(opener) <= 600 else opener[:600]

    return {
        "target_id": t.get("target_id",""),
        "subject_A": f"{t.get('firm_name','')} × {brand} — brief intro",
        "subject_B": f"Quick intro — potential fit",
        "opening_paragraph": opener,
        "alt_one_liner": (why or "Exploring alignment on current focus."),
        "personalization_rationale": f"Used fact: {fact}; Link: {link}",
        "sources_cited": link,
        "self_score_relevance_1to5": "3",
        "self_score_specificity_1to5": "3",
        "self_score_tone_1to5": "4",
        "risk_flags": "template_fallback"
    }

COPY_PROMPT_TMPL = '''
You write investor outreach email openings. Return JSON only.

ROLE CONTEXT
- Role: {{role}}                      # "advisor" or "issuer"
- Sender brand: {{brand}}
- If advisor: we represent {{issuer_name}} ({{issuer_desc}}); do not imply we are the operator.
- If issuer: we are the operator.

DEAL CONTEXT
- Geography focus: {{geo}}
- Equity needed: {{equity}}
- Differentiators: {{diffs}}
- CTA: {{cta}}

STYLE
- Professional, concise, warm. No hype. No "game-changing", "disruptive".

INPUT
You will receive TARGETS JSON with exactly {{n_targets}} targets, each with:
target_id, firm_name, person_name, strategy_tags, recent_deal_one_liner, recent_deal_link, why_fit_oneliner, sources_cited.

TASK
For EACH target, produce an object with keys:
- target_id                      # EXACTLY as provided
- subject_A
- subject_B                      # different angle
- opening_paragraph              # 60–90 words, first paragraph only
- alt_one_liner                  # 25–35 words
- personalization_rationale      # 2–3 bullets; semicolon-separated; include the exact fact used
- sources_cited                  # 1–2 plain URLs; include the URL of the fact
- self_score_relevance_1to5
- self_score_specificity_1to5
- self_score_tone_1to5
- risk_flags                     # empty if none

RULES
- Use EXACTLY ONE concrete, recent fact from recent_deal_one_liner; cite its URL in sources_cited.
- Name the person and firm naturally in the first two sentences.
- Mention geography only if natural.
- UNIQUENESS: openings must differ materially across targets.

OUTPUT
Return a JSON ARRAY with EXACTLY {{n_targets}} objects, in the SAME ORDER as input. Include target_id on each object.
'''

def _deal_fields(deal_df: pd.DataFrame) -> dict:
    row = deal_df.iloc[0].to_dict()
    role = str(row.get('our_role','') or '').strip().lower()
    if role not in ('advisor','issuer'):
        role = 'advisor' if str(row.get('hat/persona','')).lower().startswith('advisor') else 'issuer'
    issuer_name  = str(row.get('issuer_company_name','') or '').strip()
    issuer_desc  = str(row.get('issuer_company_shortdesc','') or '').strip()
    brand        = str(row.get('sender_brand','') or '').strip() or ('Atoll' if role=='advisor' else issuer_name or 'Orbit')
    return {
        'role': role,
        'brand': brand,
        'issuer_name': issuer_name,
        'issuer_desc': issuer_desc,
        'geo': row.get('geography_focus',''),
        'equity': row.get('equity_needed_usd',''),
        'diffs': row.get('differentiators',''),
        'cta': row.get('cta_preference','15-min intro next week'),
    }

def _normalize_rows(parsed):
    import json
    def to_dict(x):
        if isinstance(x, dict): return x
        if isinstance(x, str):
            s = x.strip().strip('`')
            try:
                j = json.loads(s)
                return j if isinstance(j, dict) else None
            except Exception:
                return None
        return None

    if isinstance(parsed, dict) and 'rows' in parsed:
        items = parsed['rows']
    else:
        items = parsed

    if isinstance(items, dict):
        items = [items]

    if isinstance(items, str):
        try: items = json.loads(items)
        except Exception: items = []

    if not isinstance(items, (list, tuple)):
        items = [items]

    out = []
    for it in items:
        if isinstance(it, dict): out.append(it)
        elif isinstance(it, str):
            d = to_dict(it)
            if d: out.append(d)
    return out

def _clip(s, n):
    s = s or ""
    return s[:n]

def _copy_for_chunk(deal_df, chunk_df, settings):
    client = OpenAI(api_key=settings.openai_api_key)
    deal = _deal_fields(deal_df)
    targets = [{
        'target_id': str(r.get('target_id','')),
        'firm_name': str(r.get('firm_name','')),
        'person_name': str(r.get('person_name','')),
        'strategy_tags': _clip(str(r.get('strategy_tags','')), 120),
        'recent_deal_one_liner': _clip(str(r.get('recent_deal_one_liner','')), 180),
        'recent_deal_link': str(r.get('recent_deal_link','')),
        'why_fit_oneliner': _clip(str(r.get('why_fit_oneliner','')), 140),
        'sources_cited': _clip(str(r.get('sources_cited','')), 400),
    } for _, r in chunk_df.iterrows()]
    n_targets = len(targets)

    prompt = ENV.from_string(COPY_PROMPT_TMPL).render(n_targets=n_targets, **deal)
    messages = [
        {'role':'system','content':'You are a careful, detail-oriented outreach copywriter.'},
        {'role':'user','content': prompt + '\n\nTARGETS JSON:\n' + json.dumps(targets)}
    ]

    # 1) Batch attempt
    try:
        resp = client.chat.completions.create(
            model=settings.openai_model,
            temperature=settings.openai_temperature,
            top_p=settings.openai_top_p,
            seed=settings.openai_seed,
            timeout=settings.openai_timeout_secs,
            messages=messages,
            response_format={'type':'json_object'}
        )
        raw = (resp.choices[0].message.content or '').strip().strip('`')
        parsed = json.loads(raw)
        rows = _normalize_rows(parsed)
        
        # Save debug file
        import os, uuid, pathlib
        if os.getenv("DEBUG","0") in ("1","true","True","YES"):
            pathlib.Path("/app/build/debug").mkdir(parents=True, exist_ok=True)
            with open(f"/app/build/debug/copy_{uuid.uuid4().hex}.json","w",encoding="utf-8") as f:
                f.write(raw if isinstance(raw, str) else json.dumps(parsed, ensure_ascii=False))
                
    except Exception as e:
        rows = []

    # 2) If batch failed or length mismatch, do per-target with retry
    if len(rows) != n_targets:
        rows = []
        maxr = settings.openai_max_retries
        backoff = settings.openai_retry_backoff_secs
        
        for t in targets:
            last_err = None
            for attempt in range(1, maxr+1):
                try:
                    resp = client.chat.completions.create(
                        model=settings.openai_model,
                        temperature=settings.openai_temperature,
                        top_p=settings.openai_top_p,
                        seed=settings.openai_seed,
                        timeout=settings.openai_timeout_secs,
                        messages=[
                            {'role':'system','content':'You are a careful, detail-oriented outreach copywriter.'},
                            {'role':'user','content': prompt.replace("TARGETS JSON","SINGLE TARGET JSON") + '\n\nSINGLE TARGET JSON:\n' + json.dumps([t])}
                        ],
                        response_format={'type':'json_object'}
                    )
                    raw = (resp.choices[0].message.content or '').strip().strip('`')
                    parsed = json.loads(raw)
                    cand = _normalize_rows(parsed)
                    row = cand[0] if cand else {}
                    # guarantee target_id
                    row['target_id'] = row.get('target_id') or t['target_id']
                    
                    # Save per-target debug file
                    if os.getenv("DEBUG","0") in ("1","true","True","YES"):
                        import pathlib, uuid
                        pathlib.Path("/app/build/debug").mkdir(parents=True, exist_ok=True)
                        with open(f"/app/build/debug/copy_{t['target_id']}_{uuid.uuid4().hex}.json","w",encoding="utf-8") as f:
                            f.write(raw)
                    
                    if _valid_copy_row(row):
                        rows.append(row)
                        break
                    last_err = f"incomplete_row attempt {attempt}"
                except Exception as e:
                    last_err = f"exception attempt {attempt}: {e}"
                # retry with backoff
                if attempt < maxr:
                    _sleep_backoff(attempt, backoff)
            else:
                # after retries, produce a clearly labeled fallback so nothing is blank
                rows.append({
                    'target_id': t['target_id'],
                    'subject_A': f"Intro — {t.get('firm_name','')}",
                    'subject_B': "Potential fit",
                    'opening_paragraph': "Quick intro based on your recent activity; open to a brief chat?",
                    'alt_one_liner': "Exploring alignment based on your recent focus.",
                    'personalization_rationale': f"fallback; {last_err or 'no_detail'}",
                    'sources_cited': t.get('recent_deal_link','') or t.get('sources_cited',''),
                    'self_score_relevance_1to5': '2',
                    'self_score_specificity_1to5': '2',
                    'self_score_tone_1to5': '3',
                    'risk_flags': 'fallback'
                })
    # Guarantee target_id by order
    for i, r in enumerate(rows):
        if not r.get('target_id'):
            r['target_id'] = targets[i]['target_id']
    return rows

def write_copy(deal_df: pd.DataFrame, enriched_df: pd.DataFrame, settings: Settings) -> pd.DataFrame:
    # Chunk the input to avoid token limits
    batch_n = int(getattr(settings, "llm_batch_size", 3) or 3)
    chunks = [enriched_df.iloc[i:i+batch_n].copy() for i in range(0, len(enriched_df), batch_n)]
    all_rows = []
    for chunk in chunks:
        rows_chunk = _copy_for_chunk(deal_df, chunk, settings)
        all_rows.extend(rows_chunk)
    
    # Build DataFrame from all rows with template fallback
    REQUIRED = ["target_id","subject_A","subject_B","opening_paragraph","alt_one_liner","personalization_rationale","sources_cited"]
    
    out_rows = []
    for i, r in enumerate(all_rows):
        # reinsert target_id by order if missing
        if not isinstance(r, dict):
            r = {}
        if not r.get("target_id") and i < len(enriched_df):
            r["target_id"] = str(enriched_df.iloc[i].get('target_id',''))

        # if missing required keys, synthesize with deterministic template
        if any(not str(r.get(k,"")).strip() for k in REQUIRED):
            deal = _deal_fields(deal_df)
            out_rows.append(_template_copy_row(deal, enriched_df.iloc[i].to_dict()))
        else:
            out_rows.append(r)

    df = pd.DataFrame(out_rows)

    # guarantee at least placeholder rows using template
    if df.empty:
        deal = _deal_fields(deal_df)
        df = pd.DataFrame([_template_copy_row(deal, r.to_dict()) for _, r in enriched_df.iterrows()])

    return df