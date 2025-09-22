from pydantic import BaseModel
import os
class Settings(BaseModel):
  openai_api_key: str | None = os.getenv('OPENAI_API_KEY')
  openai_model: str = os.getenv('OPENAI_MODEL','gpt-4o-mini')
  openai_temperature: float = float(os.getenv('OPENAI_TEMPERATURE','0.2'))
  openai_top_p: float = float(os.getenv('OPENAI_TOP_P','0.0'))
  openai_seed: int = int(os.getenv('OPENAI_SEED','42'))
  openai_timeout_secs: int = int(os.getenv("OPENAI_TIMEOUT_SECS", "60"))
  openai_max_retries: int = int(os.getenv("OPENAI_MAX_RETRIES", "3"))
  openai_retry_backoff_secs: float = float(os.getenv("OPENAI_RETRY_BACKOFF_SECS", "2"))
  http_timeout_secs: int = int(os.getenv('HTTP_TIMEOUT_SECS','30'))
  llm_batch_size: int = int(os.getenv('LLM_BATCH_SIZE','1'))
  max_concurrency: int = int(os.getenv('MAX_CONCURRENCY','5'))
  search_mode: str = os.getenv("SEARCH_MODE", "SITE_ONLY").upper()  # SITE_ONLY | SERPAPI | APIFY_SERP | APIFY_CRAWL | INTELLIGENT
  use_llm_in_enrich: bool = os.getenv('USE_LLM_IN_ENRICH','0') in ('1','true','True','YES')
  allow_partial_batch: bool = os.getenv('ALLOW_PARTIAL_BATCH','1') in ('1','true','True','YES')
  serpapi_key: str | None = os.getenv("SERPAPI_API_KEY")

  # Apify
  apify_token: str | None = os.getenv("APIFY_TOKEN")
  apify_timeout_secs: int = int(os.getenv("APIFY_TIMEOUT_SECS", "60"))
  apify_serp_actor_id: str = os.getenv("APIFY_SERP_ACTOR_ID", "apify/google-search-scraper")
  apify_crawl_actor_id: str = os.getenv("APIFY_CRAWL_ACTOR_ID", "apify/website-content-crawler")
  apify_serp_max_results: int = int(os.getenv("APIFY_SERP_MAX_RESULTS", "20"))
  apify_crawl_max_pages: int = int(os.getenv("APIFY_CRAWL_MAX_PAGES", "10"))
  apify_crawl_max_depth: int = int(os.getenv("APIFY_CRAWL_MAX_DEPTH", "2"))
