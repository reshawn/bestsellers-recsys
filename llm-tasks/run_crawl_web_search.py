import asyncio
import json
import os
from search import *

INPUT_FILE = "./data/search_urls_res_chkpnt_save.jsonl"
CHECKPOINT_FILE = "./data/scrape_checkpoint.pkl"
OUTPUT_FILE = "./data/query_contexts.json"


def load_urls_dict(path: str) -> dict[str, list[str]]:
    """Load {query: [urls]} from either a standard JSON dict or a JSONL file."""
    with open(path, "r", encoding="utf-8") as f:
        raw = f.read().strip()
    if not raw:
        return {}
    try:
        data = json.loads(raw)
        if isinstance(data, dict):
            return data
    except json.JSONDecodeError:
        pass

    completed: dict[str, list[str]] = {}
    for line in raw.splitlines():
        if line.strip():
            row = json.loads(line)
            completed[row["query"]] = row["urls"]
    return completed

import time
import subprocess
from dotenv import load_dotenv
load_dotenv() # load .env with keys

async def main():

    # Start pproxy with a fresh asyncio loop (fixes Python 3.13 uvloop crash)
    # that crash is the older library expecting an event loop to be running automatically, which is no longer the case in python, so the fix is to manually create one. having the process here just eliminates the need of starting it in a colab cell, and terminates it when the function is finished.
    HOST = "nl.socks.nordhold.net"
    USER = os.getenv('NORD_SERVICE_USERNAME')
    PASS = os.getenv('NORD_SERVICE_PASSWORD')
    proxy_proc = subprocess.Popen(
        [
            "python", "-c",
            "import asyncio; _l = asyncio.new_event_loop(); asyncio.set_event_loop(_l); asyncio.get_event_loop = lambda: _l; from pproxy.server import main; main()",
            "-l", "http://127.0.0.1:8888",
            "-r", f"socks5://{HOST}:1080#{USER}:{PASS}",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    time.sleep(1.5)

    try:
        completed = load_urls_dict(INPUT_FILE)
        c2= {}
        print(len(completed.items()))
        for c in completed.items():
          if len(c[1]) > 0:
            c2[c[0]]=[c[1][0]] # restrict to 1 url per query for runtime savings
        completed = c2
        scraped = 0
        while len(completed.items()) != scraped:
          query_contexts = await scrape_contexts(completed, CHECKPOINT_FILE)
          with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
              json.dump(query_contexts, f, ensure_ascii=False, indent=2)
          print(f"Done. Saved {len(query_contexts)} query contexts to {OUTPUT_FILE}")    
          print(f'Expected number of outputs:{sum([len(completed[key]) for key in completed.keys()])}')
          print(f'Received number of outputs: {sum([len(query_contexts[key]) for key in query_contexts.keys()])}')
          scraped = len(query_contexts)
    finally:
        proxy_proc.terminate()

if __name__ == "__main__":
    asyncio.run(main())