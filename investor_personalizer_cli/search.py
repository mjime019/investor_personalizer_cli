import httpx, tldextract, re, math
from typing import List
from bs4 import BeautifulSoup
from .config import Settings

CANDIDATE_PATHS = [
  "/", "/news", "/press", "/press-releases", "/insights", "/updates", "/media",
  "/blog", "/investors", "/our-strategies", "/strategy", "/portfolio", "/transactions", "/acquisitions"
]
NEWSY_PAT = re.compile(r"(news|press|insight|update|media|blog|investor|strategy|portfolio|transaction|acquisit|deal)", re.I)

# reputable press domains we like
PRESS_WHITELIST = [
  "wsj.com","ft.com","bloomberg.com","reuters.com","nytimes.com",
  "bisnow.com","globest.com","therealdeal.com","costar.com","pensionsandinvestments.com",
  "prnewswire.com","businesswire.com","globenewswire.com"
]

def _to_str_or_empty(x) -> str:
  if x is None: return ""
  if isinstance(x, float) and (math.isnan(x) or x in (float("inf"), float("-inf"))): return ""
  s = str(x).strip()
  if s.lower() in ("nan","none","null"): return ""
  return s

def _ok(url: str, timeout: int) -> bool:
  try:
    r=httpx.head(url, timeout=timeout, follow_redirects=True)
    if 200 <= r.status_code < 400: return True
  except Exception: pass
  try:
    r=httpx.get(url, timeout=timeout, headers={"User-Agent":"Mozilla/5.0"})
    return 200 <= r.status_code < 400 and "text" in r.headers.get("content-type","")
  except Exception: return False

def _abs(base: str, path: str) -> str:
  return (base[:-1] if base.endswith("/") else base) + path

def _discover_from_sitemap(base, settings: Settings):
  urls=[]
  for path in ["/sitemap.xml","/sitemap_index.xml","/sitemap-news.xml"]:
    u=base+path
    try:
      r=httpx.get(u, timeout=settings.http_timeout_secs, headers={"User-Agent":"Mozilla/5.0"})
      if r.status_code==200 and "xml" in r.headers.get("content-type",""):
        for m in re.findall(r"<loc>(.*?)</loc>", r.text, re.I):
          if NEWSY_PAT.search(m): urls.append(m.strip())
          if len(urls)>=12: break
    except Exception: pass
    if len(urls)>=12: break
  return urls

def site_only_links(website: str, settings: Settings) -> List[str]:
  website=_to_str_or_empty(website)
  if not website: return []
  if not website.startswith("http"): website="https://"+website.strip("/")
  dom=tldextract.extract(website)
  base=f"https://{dom.registered_domain}" if dom.registered_domain else website

  base_first=[base]+[_abs(base,p) for p in CANDIDATE_PATHS]  # don't gate on _ok
  discovered=[]
  try:
    r=httpx.get(base, timeout=settings.http_timeout_secs, headers={"User-Agent":"Mozilla/5.0"})
    if r.status_code==200:
      soup=BeautifulSoup(r.text,"html.parser")
      for a in soup.find_all("a"):
        h=a.get("href",""); 
        if not h or h.startswith("#"): continue
        u=base+h if h.startswith("/") else (h if h.startswith("http") else "")
        if not u: continue
        if NEWSY_PAT.search(u) and _ok(u, settings.http_timeout_secs):
          discovered.append(u)
          if len(discovered)>=8: break
  except Exception: pass

  discovered += _discover_from_sitemap(base, settings)

  seen=set(); out=[]
  for u in base_first+discovered:
    if u and u not in seen:
      seen.add(u); out.append(u)
      if len(out)>=14: break
  return out

def _domain(url: str) -> str:
  d=tldextract.extract(url)
  return ".".join(part for part in [d.domain, d.suffix] if part)

def _press_ok(url: str) -> bool:
  d=_domain(url)
  return any(d.endswith(w) for w in PRESS_WHITELIST)

def bing_search(firm: str, website: str, settings: Settings) -> List[str]:
    if not settings.bing_key: return []
    # Prefer firm + JV/acquisition context; bias to last 24 months via freshness
    q = f'"{firm}" (investment OR "joint venture" OR acquisition OR portfolio OR raises) (press OR news)'
    try:
        r = httpx.get(
            settings.bing_endpoint,
            params={"q": q, "count": 20, "mkt": "en-US", "freshness": "Year"},
            headers={"Ocp-Apim-Subscription-Key": settings.bing_key, "User-Agent": "Mozilla/5.0"},
            timeout=settings.http_timeout_secs
        )
        items = (r.json().get("webPages") or {}).get("value", [])
        links = [it.get("url", "") for it in items if it.get("url")]
        # score: whitelist first, then rest
        scored = []
        for u in links:
            d = _domain(u)
            score = 10 if _press_ok(u) else 1
            # small boost if domain matches firm's registered domain (firms sometimes host press on subdomains)
            score += 2 if website and _domain(website) and d.endswith(_domain(website)) else 0
            scored.append((score, u))
        scored.sort(reverse=True)
        uniq, seen = [], set()
        for _, u in scored:
            if u not in seen:
                seen.add(u); uniq.append(u)
            if len(uniq) >= 10: break
        return uniq
    except Exception:
        return []

def serpapi_search(firm: str, website: str, settings: Settings) -> List[str]:
    if not settings.serpapi_key: return []
    q = f'"{firm}" (investment OR "joint venture" OR acquisition OR portfolio OR raises) press'
    try:
        r = httpx.get(
            "https://serpapi.com/search.json",
            params={"engine": "google", "q": q, "num": "20", "api_key": settings.serpapi_key, "hl": "en"},
            timeout=settings.http_timeout_secs, headers={"User-Agent":"Mozilla/5.0"}
        )
        items = (r.json().get("organic_results") or [])
        links = [it.get("link", "") for it in items if it.get("link")]
        scored = []
        for u in links:
            d = _domain(u)
            score = 10 if _press_ok(u) else 1
            score += 2 if website and _domain(website) and d.endswith(_domain(website)) else 0
            scored.append((score, u))
        scored.sort(reverse=True)
        uniq, seen = [], set()
        for _, u in scored:
            if u not in seen:
                seen.add(u); uniq.append(u)
            if len(uniq) >= 10: break
        return uniq
    except Exception:
        return []

def pick_links_for_firm(firm: str, website: str, settings: Settings) -> List[str]:
  mode=settings.search_mode
  site_links = site_only_links(website, settings)
  press_links: List[str] = []
  if mode=="BING": press_links = bing_search(firm, website, settings)
  elif mode=="SERPAPI": press_links = serpapi_search(firm, website, settings)
  # merge: prioritize press first, then firm links; keep order & unique
  seen=set(); merged=[]
  for u in press_links + site_links:
    if u and u not in seen:
      seen.add(u); merged.append(u)
  return merged[:14]