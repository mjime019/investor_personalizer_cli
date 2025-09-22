import httpx, tldextract, re, math, time, json
from typing import List, Dict, Any
from bs4 import BeautifulSoup
from .config import Settings
from .intelligence import SmartFilter, AutoFallback, analyze_url_content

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

APIFY_BASE = "https://api.apify.com/v2"

def _apify_run_sync(actor_id: str, token: str, payload: dict, timeout: int) -> list[dict]:
    """
    Run an actor synchronously and return dataset items (list of dicts).
    """
    url = f"{APIFY_BASE}/acts/{actor_id.replace('/','~')}/run-sync-get-dataset-items"
    r = httpx.post(url, params={"token": token}, json=payload, timeout=timeout, headers={"User-Agent": "Mozilla/5.0"})
    r.raise_for_status()
    # Apify returns JSON array
    return r.json() if r.text.strip().startswith("[") else []

def apify_serp_search(firm: str, website: str, settings: Settings) -> list[str]:
    if not settings.apify_token: return []
    q = f'"{firm}" (investment OR "joint venture" OR acquisition OR portfolio OR raises) press'
    payload = {
        "queries": [q],
        "maxPagesPerQuery": 1,
        "maxResultsPerQuery": settings.apify_serp_max_results,
        "countryCode": "us",
        "languageCode": "en",
        "includeUnfilteredResults": False
    }
    try:
        items = _apify_run_sync(settings.apify_serp_actor_id, settings.apify_token, payload, settings.apify_timeout_secs)
        links = []
        # Known fields in apify/google-search-scraper items: url / link, title, snippet, source
        for it in items:
            url = it.get("url") or it.get("link")
            if url: links.append(url)
        # score/whitelist like before
        scored = []
        for u in links:
            d = _domain(u)
            score = 10 if _press_ok(u) else 1
            if website and _domain(website) and d.endswith(_domain(website)): score += 2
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

def apify_crawl_site(website: str, settings: Settings) -> list[str]:
    """Crawl the firm site (and news/press pages) and return candidate URLs."""
    if not settings.apify_token or not website:
        return []
    start = [{"url": website}]
    # Optionally include common press endpoints as seeds
    for path in ("/news", "/press", "/insights", "/media", "/investors", "/newsroom"):
        start.append({"url": website.rstrip("/") + path})
    payload = {
        "startUrls": start,
        "maxCrawlDepth": settings.apify_crawl_max_depth,
        "maxPagesPerCrawl": settings.apify_crawl_max_pages,
        "useSitemaps": True,
        "crawlerType": "playwright:chrome",   # more robust
        "maxConcurrency": 2,
        "downloadMedia": False,
        "useBrowser": "ALL",
        "includeUrlGlobs": [],
        "excludeUrlGlobs": [],
        "pageFunction": "async function pageFunction(context) { return { url: context.request.url }; }"
    }
    try:
        items = _apify_run_sync(settings.apify_crawl_actor_id, settings.apify_token, payload, settings.apify_timeout_secs)
        urls = [it.get("url") for it in items if it.get("url")]
        # keep firm site only
        firm_dom = _domain(website) or ""
        urls = [u for u in urls if _domain(u).endswith(firm_dom)]
        # de-dup & keep likely news/deal pages first
        scored = []
        for u in urls:
            sc = 0
            if any(k in u for k in ("news","press","insights","story","investors","announcement")): sc += 2
            scored.append((sc, u))
        scored.sort(reverse=True)
        uniq, seen = [], set()
        for _, u in scored:
            if u not in seen:
                seen.add(u); uniq.append(u)
            if len(uniq) >= 12: break
        return uniq
    except Exception:
        return []

def pick_links_for_firm(firm: str, website: str, settings: Settings) -> List[str]:
    """Enhanced link picking with intelligence engine and auto-fallback."""
    
    # Initialize intelligence components
    smart_filter = SmartFilter(settings)
    auto_fallback = AutoFallback(settings)
    
    # Try different search modes with intelligent fallback
    search_modes = [settings.search_mode]
    
    # Handle INTELLIGENT mode - use smart fallback chain
    if settings.search_mode == "INTELLIGENT":
        search_modes = ['SERPAPI', 'APIFY_SERP', 'APIFY_CRAWL', 'SITE_ONLY']
    elif settings.search_mode != "SITE_ONLY":
        # Add fallback chain for other modes
        fallback_chain = ['SERPAPI', 'APIFY_SERP', 'APIFY_CRAWL', 'SITE_ONLY']
        try:
            current_index = fallback_chain.index(settings.search_mode)
            search_modes.extend(fallback_chain[current_index + 1:])
        except ValueError:
            search_modes.extend(['SERPAPI', 'APIFY_SERP', 'APIFY_CRAWL', 'SITE_ONLY'])
    
    best_results = []
    best_score = 0.0
    
    for mode in search_modes:
        # Get raw results based on mode
        raw_results = _get_raw_results(mode, firm, website, settings)
        
        if not raw_results:
            continue
        
        # Convert to SearchResult objects
        search_results = []
        for result in raw_results:
            if isinstance(result, str):  # Simple URL
                search_results.append({
                    'url': result,
                    'title': '',
                    'snippet': '',
                    'source': mode,
                    'score': 1.0
                })
            else:  # Dict with metadata
                search_results.append({
                    'url': result.get('url', result.get('link', '')),
                    'title': result.get('title', ''),
                    'snippet': result.get('snippet', ''),
                    'source': mode,
                    'score': result.get('score', 1.0)
                })
        
        # Apply smart filtering and scoring
        enhanced_results = smart_filter.filter_and_score_results(search_results, firm, website)
        
        # Check if we should continue with fallback
        should_fallback, next_mode = auto_fallback.should_fallback(enhanced_results, mode)
        
        # Calculate average score for this mode
        if enhanced_results:
            avg_score = sum(r.final_score for r in enhanced_results) / len(enhanced_results)
            if avg_score > best_score:
                best_results = enhanced_results
                best_score = avg_score
        
        # If we have good results, use them
        if not should_fallback and enhanced_results:
            break
    
    # Extract URLs from best results
    if best_results:
        return [r.url for r in best_results[:15]]  # Limit to top 15
    
    # Final fallback to site-only
    return site_only_links(website, settings)


def _get_raw_results(mode: str, firm: str, website: str, settings: Settings) -> List[Any]:
    """Get raw results from the specified search mode."""
    if mode == "SITE_ONLY":
        return site_only_links(website, settings)
    elif mode == "SERPAPI":
        return serpapi_search(firm, website, settings)
    elif mode == "APIFY_SERP":
        return apify_serp_search(firm, website, settings)
    elif mode == "APIFY_CRAWL":
        return apify_crawl_site(website, settings)
    else:
        return []