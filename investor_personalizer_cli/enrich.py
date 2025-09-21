import re, datetime, pandas as pd, math
from bs4 import BeautifulSoup
import httpx
from .config import Settings
from .search import pick_links_for_firm, _domain, PRESS_WHITELIST
from openai import OpenAI

def _norm_cell(v):
    if v is None:
        return ""
    if isinstance(v, list):
        return "; ".join(str(x) for x in v)
    if isinstance(v, dict):
        import json
        return json.dumps(v, ensure_ascii=False)
    return str(v)

DATE_PAT = re.compile(r"(?:(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\s+\d{4})|(\d{4})")
DEAL_PAT = re.compile(r"(acquire|acquisition|invest|investment|joint venture|JV|raise|fund|portfolio|asset|units|sq|square|development|partner)", re.I)

LLM_ENRICH_PROMPT = """
You refine investor-target enrichment from raw web snippets.

INPUT
- firm_name: {{firm}}
- person_name: {{person}}
- role_title: {{role}}
- website: {{website}}
- deal_context_geo: {{geo}}
- raw_titles: {{titles}}
- raw_snippets: {{snips}}

TASK
Return a compact JSON object with fields:
- check_size_notes: short; "Unknown — ..." if uncertain.
- strategy_tags: 3–6 tags; specific (e.g., "Sunbelt; programmatic JV; operating partner; core-plus").
- recent_deal_one_liner: ≤20 words; include (Mon YYYY) if you can infer; otherwise firm focus line.
- recent_deal_link: pick the best matching URL from sources below.
- why_fit_oneliner: ≤18 words; tie to geo/buy box only if clearly relevant.
- confidence_1to5: integer 1–5.

Rules:
- No fabrication; prefer site facts from provided sources.
- If month/year is unclear, omit date rather than guessing.

Return only JSON.
"""

def _to_str_or_empty(x) -> str:
  if x is None: return ""
  if isinstance(x, float) and (math.isnan(x) or x == float("inf") or x == float("-inf")):
    return ""
  s = str(x).strip()
  if s.lower() in ("nan", "none", "null"): return ""
  return s

def _fetch(url: str, timeout: int) -> str | None:
  try:
    r=httpx.get(url, timeout=timeout, headers={'User-Agent':'Mozilla/5.0'}, follow_redirects=True)
    if r.status_code==200 and 'text' in r.headers.get('content-type',''): return r.text
  except Exception: return None
  return None

def _infer_check_size(text: str) -> str | None:
  m=re.search(r'\$\s?([0-9,.]+)\s?(million|billion|m|bn)',text,re.I)
  if m: return f"Approx. ${m.group(1)} {m.group(2)} (inferred)"
  return None

def _extract_recent(html: str) -> tuple[str|None, str|None]:
  soup=BeautifulSoup(html,'html.parser')
  ttl=soup.title.get_text(strip=True) if soup.title else None
  date=None
  for tag in soup.find_all(['time','meta','span','p','h6']):
    t = tag.get('datetime') or tag.get('content') or tag.get_text(' ', strip=True)
    if t and re.search(r'(20\d{2})', t):
      date=t[:60]; break
  return ttl, date

def _score_page(url: str, html: str) -> int:
    score = 0
    if not html: return score
    if DEAL_PAT.search(html): score += 3
    if "press" in url or "news" in url: score += 2
    # press domain boost
    d = _domain(url)
    if any(d.endswith(w) for w in PRESS_WHITELIST): score += 3
    # recency hint
    m = DATE_PAT.search(html)
    if m:
        y = None
        if m.group(2) and len(m.group(2)) == 4:
            y = int(m.group(2))
        if y and y >= (datetime.date.today().year - 2):
            score += 2
    return score

def _first_sentence(html: str) -> str:
    soup = BeautifulSoup(html, 'html.parser')
    for tag in soup.find_all(['p','li']):
        t = tag.get_text(" ", strip=True)
        if 40 <= len(t) <= 180:
            return t
    return (soup.title.get_text(strip=True) if soup.title else "")[:140]

def _llm_refine(settings: Settings, firm: str, person: str, role: str, website: str, geo: str, urls_html: list[tuple[str,str]]):
    client = OpenAI(api_key=settings.openai_api_key) if settings.openai_api_key else None
    if not client:
        return None
    titles = []
    snips  = []
    for url, html in urls_html:
        if not html: 
            continue
        soup = BeautifulSoup(html, 'html.parser')
        t = (soup.title.get_text(strip=True) if soup.title else "")[:160]
        p = ""
        for tag in soup.find_all(['p','li']):
            p = tag.get_text(" ", strip=True)
            if 40 <= len(p) <= 240:
                break
        titles.append({"url": url, "title": t})
        snips.append({"url": url, "snippet": p[:240]})
    from jinja2 import Template
    rendered = Template(LLM_ENRICH_PROMPT).render(
        firm=firm, person=person, role=role, website=website, geo=geo,
        titles=titles, snips=snips
    )
    resp = client.chat.completions.create(
        model=settings.openai_model,
        temperature=settings.openai_temperature,
        top_p=settings.openai_top_p,
        seed=settings.openai_seed,
        messages=[
            {"role":"system","content":"You are a precise research summarizer. Be concise and factual."},
            {"role":"user","content":rendered}
        ],
        response_format={"type":"json_object"},
    )
    import json
    try:
        data = json.loads(resp.choices[0].message.content)
        return data
    except Exception:
        return None

def enrich_target(row: dict, settings: Settings) -> dict:
    # ---- safe getters ----
    def _get(x, k):
        v = x.get(k, "")
        if v is None: return ""
        if isinstance(v, float) and (math.isnan(v) or v in (float("inf"), float("-inf"))): return ""
        s = str(v).strip()
        return "" if s.lower() in ("nan","none","null") else s

    firm       = _get(row, 'firm_name')
    website    = _get(row, 'website')
    person     = _get(row, 'person_name')
    role       = _get(row, 'role_title')
    hq         = _get(row, 'hq_location')
    email      = _get(row, 'email')

    # ---- initialize EVERYTHING before use (prevents UnboundLocalError) ----
    check_size: str | None = None
    recent_blurb: str | None = None
    recent_link: str | None = None
    tags: str = 'multifamily; operating partner; programmatic JV; Sunbelt'
    why_fit: str = 'Programmatic JV appetite aligns with Miami/Sunbelt roll-up'
    confidence: int = 3
    notes: list[str] = []
    urls_html: list[tuple[str, str | None]] = []

    # ---- collect candidate links (site + press if enabled) ----
    links = pick_links_for_firm(firm, website, settings)
    if not links and website:
        links = [website]
    chosen = links[:5]  # try up to 5

    # ---- fetch + score pages; prefer press/news + recent deal-like pages ----
    best: tuple[str, str] | None = None
    best_score = -1
    for url in chosen:
        html = _fetch(url, settings.http_timeout_secs)
        urls_html.append((url, html))
        if html:
            sc = _score_page(url, html)
            if sc > best_score:
                best_score = sc
                best = (url, html)
            if not check_size:
                check_size = _infer_check_size(html)
        notes.append(f'used: {url}')

    if best:
        recent_link, best_html = best
        recent_blurb = _first_sentence(best_html)

    # ---- fallbacks if still empty ----
    if not check_size:
        check_size = 'Unknown — no public disclosure; inferred from fund/press if available.'
    if not recent_link:
        recent_link = website or (links[0] if links else '')
    if not recent_blurb:
        recent_blurb = 'No specific recent item found; using firm overview.'

    # ---- sources_cited: guarantee ≥1 URL ----
    sources_cited = '; '.join([u for u, _ in urls_html if u]) or (website or recent_link)
    source_notes = '; '.join(notes) if notes else 'used base + common sections'

    # ---- optional LLM refinement (tighten fields; never blank them) ----
    if getattr(settings, 'use_llm_in_enrich', False):
        try:
            llm = _llm_refine(settings, firm, person, role, website, "", urls_html)
        except Exception:
            llm = None
        if llm:
            check_size = llm.get('check_size_notes') or check_size
            tags       = llm.get('strategy_tags') or tags
            rb         = llm.get('recent_deal_one_liner') or recent_blurb
            rl         = llm.get('recent_deal_link') or recent_link
            recent_blurb = rb[:120] if rb else recent_blurb
            recent_link  = rl or recent_link
            why_fit   = llm.get('why_fit_oneliner') or why_fit
            try:
                confidence = int(llm.get('confidence_1to5', confidence))
            except Exception:
                pass

    # Normalize fields that might be lists/dicts to strings
    tags = _norm_cell(tags)
    sources_cited = _norm_cell(sources_cited)
    source_notes = _norm_cell(source_notes)
    recent_blurb = _norm_cell(recent_blurb)
    check_size = _norm_cell(check_size)
    why_fit = _norm_cell(why_fit)

    return {
        'batch_id':     _get(row, 'batch_id'),
        'target_id':    _get(row, 'target_id'),
        'firm_name':    firm,
        'person_name':  person,
        'role_title':   role,
        'email':        email,
        'website':      website,
        'hq_location':  hq,
        'check_size_notes':      check_size,
        'strategy_tags':         tags,
        'recent_deal_one_liner': (recent_blurb or '')[:120],
        'recent_deal_link':      recent_link or '',
        'why_fit_oneliner':      why_fit,
        'source_notes':          source_notes,
        'sources_cited':         sources_cited,
        'confidence_1to5':       confidence,
        'last_verified_date':    datetime.date.today().isoformat(),
    }

def enrich_batch(deal_df: pd.DataFrame, targets_df: pd.DataFrame, batch_id: str, settings: Settings) -> pd.DataFrame:
    sub = targets_df[targets_df['batch_id'] == batch_id].copy()
    if len(sub) == 0:
        raise ValueError(f'No rows for batch {batch_id}')
    rows = [enrich_target(r, settings) for r in sub.to_dict(orient='records')]
    return pd.DataFrame(rows)
