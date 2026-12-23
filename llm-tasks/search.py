import os
import asyncio
import requests
import json
import pandas as pd
from dotenv import load_dotenv
load_dotenv() # load .env with keys
import random
import time
from ddgs import DDGS
from ddgs.exceptions import DDGSException, RatelimitException
from tqdm import tqdm
from crawl4ai import AsyncWebCrawler, BrowserConfig, CacheMode, CrawlerRunConfig
from crawl4ai.async_dispatcher import MemoryAdaptiveDispatcher
from crawl4ai.content_filter_strategy import PruningContentFilter
from crawl4ai.markdown_generation_strategy import DefaultMarkdownGenerator
from dotenv import load_dotenv
import contextlib
import pickle
load_dotenv() # load .env with keys

USER = os.getenv('NORD_SERVICE_USERNAME')
PASS = os.getenv('NORD_SERVICE_PASSWORD')

# Rotate across multiple NordVPN SOCKS5 endpoints when one gets throttled
NORD_PROXIES = [
    f"socks5h://{USER}:{PASS}@us.socks.nordhold.net:1080",
    f"socks5h://{USER}:{PASS}@nl.socks.nordhold.net:1080",
    f"socks5h://{USER}:{PASS}@se.socks.nordhold.net:1080",
]
NORD_PROXY = NORD_PROXIES[1]

def search_urls(
    query: str,
    max_results: int = 5,
    max_retries: int = 5000,
    backend: str = "duckduckgo,yahoo,startpage",  # Consistent shortlist with fallback - yahoo relies on bing, startpage relies on google+bing
) -> list[str]:
    def normalize_url(url: str) -> str:
        # brave returns relative addresses, this was an attempt to resolve, but its a redirect link. doesnt work directly with crawl4ai which doesnt detect the redirect. giving up on it for now if possible.
        url = url.strip()
        if url.startswith("/go/v1/"):
            return f"https://search.brave.com/{url}"
        return url
    """Search with ~1–2s jittered throttling and exponential backoff; returns URLs for Crawl4AI."""
    time.sleep(random.uniform(1.0, 2.0))  # Baseline throttle to avoid IP bans

    for attempt in range(max_retries):
        try:
          results = DDGS(proxy=NORD_PROXY).text(query, max_results=max_results, region="us-en", backend=backend)
          return [r["href"] for r in results if r.get("href")]

        except (RatelimitException, DDGSException) as e:
            if attempt == max_retries - 1:
                raise
            # wait = (2 ** (attempt + 2)) + random.uniform(0.5, 2.0)  # ~4s, ~8s, ~16s, ~32s...
            wait = random.uniform(1,2)
            print(f"Search throttled ({e}); retrying in {wait:.1f}s...")
            time.sleep(wait)

    return []


def run_bulk_search(queries: list[str], checkpoint_path: str = "search_checkpoint.jsonl") -> list[str]:
    """Run bulk queries with JSONL append-only checkpoints; returns unique URLs for Crawl4AI."""
    completed: dict[str, list[str]] = {}
    failed_count = 0

    # 1. Load previously completed queries if resuming an interrupted run
    if os.path.exists(checkpoint_path):
        with open(checkpoint_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    row = json.loads(line)
                    completed[row["query"]] = row["urls"]

    # 2. Query only what's left and flush each result to disk immediately
    for query in tqdm(queries, total=len(queries)):
        if query in completed:
            continue
        urls = search_urls(query)
        completed[query] = urls
        with open(checkpoint_path, "a", encoding="utf-8") as f:
          f.write(json.dumps({"query": query, "urls": urls}) + "\n")
          f.flush()
        if len(urls)==0:
          failed_count +=1
          print(f'Failed row. Failed Count: {failed_count} Query: {query}')

    # 3. Return deduplicated URLs ready for Crawl4AI's crawler.arun_many(urls)
    # return list(dict.fromkeys(url for urls in completed.values() for url in urls))
    return completed





async def scrape_contexts(
    completed: dict[str, list[str]],
    checkpoint_path: str = "scrape_checkpoint.pkl",
    max_concurrency: int = 8,
) -> dict[str, list[dict[str, str]]]:
    """Deduplicate URLs from `completed`, scrape clean Markdown via Crawl4AI, and map back to queries."""
    # 1. Load already-scraped URLs from JSONL checkpoint to resume interrupted runs
    scraped: dict[str, str] = {}
    if os.path.exists(checkpoint_path):
      with open(checkpoint_path, "rb") as f:
          scraped = pickle.load(f)

    # 2. Deduplicate URLs across all queries and keep only unscraped ones
    all_urls = dict.fromkeys([url for urls in completed.values() for url in urls])
    pending_urls = [url for url in all_urls if url not in scraped]
    print(f'Number of pending urls:{len(pending_urls)}')
    if pending_urls:
        # Strip boilerplate HTML tags, then prune low-density blocks into fit_markdown
        md_gen = DefaultMarkdownGenerator(
            content_filter=PruningContentFilter(threshold=0.45, threshold_type="dynamic")
        )
        run_cfg = CrawlerRunConfig(
            cache_mode=CacheMode.BYPASS,
            excluded_tags=["nav", "footer", "header", "aside"],
            markdown_generator=md_gen,
            stream=True,  # Yield each result as it finishes instead of waiting for the full batch
        )
        dispatcher = MemoryAdaptiveDispatcher(
            memory_threshold_percent=80.0,
            max_session_permit=max_concurrency,
        )

        # 3. Crawl concurrently and flush each finished URL immediately to disk
        # for using the nord proxy, run these in colab session cell
        # !pip install -q pproxy 
        # get_ipython().system_raw(f"pproxy -l http://127.0.0.1:8888 -r socks5://us.socks.nordhold.net:1080#{USER}:{PASS} &")
        async with AsyncWebCrawler(config=BrowserConfig(headless=True, verbose=False, proxy="http://127.0.0.1:8888")) as crawler:
            with open(os.devnull, "w") as devnull:
              with contextlib.redirect_stderr(devnull): #contextlib.redirect_stdout(devnull),
                async for res in await crawler.arun_many(pending_urls, config=run_cfg, dispatcher=dispatcher):
                    # Fall back to raw_markdown if heuristic pruning over-cuts a sparse page
                    if res.success: context = (res.markdown.fit_markdown or res.markdown.raw_markdown)
                    else: continue
                    print(f"Instance completed.{len(scraped)}/{len(pending_urls)}. context length:{len(context)}")
                    scraped[res.url] = context
                    with open(checkpoint_path, "wb") as f:
                      pickle.dump(scraped, f)
                    # with open(checkpoint_path, "a", encoding="utf-8") as f:
                    #   f.write(json.dumps({"url": res.url, "context": context}) + "\n")
                    #   f.flush()


    # 4. Re-attach scraped contexts back to their original queries in `completed`
    return {
        query: [{"url": u, "context": scraped[u]} for u in urls if scraped.get(u)]
        for query, urls in completed.items()
    }


# Usage:
# query_contexts = asyncio.run(scrape_contexts(completed))


def brave_context_search(query, qlabel):
  '''
  uses brave search api for llm context web search results
  defaults detailed here https://api-dashboard.search.brave.com/documentation/services/llm-context#api-reference
  an attempt gave a response higher than the defaults, 23 sources, 12k tokens counted by anthropic, and theres no repo for latest defaults, so specifying, and maybe still expect a higher or imprecise result
  '''
  parent_dir = os.path.dirname(os.getcwd())
  file_path = f'{parent_dir}/grounding_records/{qlabel}.json'
  if os.path.exists(file_path):
    # print('loading from file')
    with open(file_path, "r", encoding="utf-8") as file:
      data = json.load(file)
      return data
  brave_api_key = os.getenv('BRAVE_API_KEY')
  response = requests.get(
    "https://api.search.brave.com/res/v1/llm/context",
    headers={
      "X-Subscription-Token": brave_api_key
    },
    params={
      "q": query,
      "count": 20, # max number of urls to return
      "maximum_number_of_tokens_per_url": 640
    },
  )

  save_json(response.json(), file_path, additional_vars={'label':qlabel})

  return response.json()

def save_json(data_dict, file_path, **additional_vars):
    output_data = data_dict.copy() if data_dict is not None else {}
    
    # Update with extra key-value pairs
    output_data.update(additional_vars)
    
    # Write to file
    with open(file_path, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, indent=4, ensure_ascii=False)
    
    print(f"Successfully saved JSON to {file_path}")
