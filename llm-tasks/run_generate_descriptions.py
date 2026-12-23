import asyncio
import pandas as pd
from tqdm import tqdm
import time
from generate import *
from utils import clean_title_author_fields

df = pd.read_csv("/content/drive/MyDrive/working folder/book_trends_analysis/hpl_ol_merged.csv", index_col=0) # this got merged/made in price plots 2
df = df[pd.isna(df['description'])]
df = clean_title_author_fields(df)

async def get_data(item):
  await asyncio.sleep(1)
  return item * 2


async def main():
  tasks = []
  async with asyncio.TaskGroup() as tg:
    # Schedule tasks inside the context manager
    for i, row in tqdm(df.iterrows()):
      # load the prompt template and fill the row data into it
      # this is the prompt with only examples + instruction. context gets added in the anthropic_generate function in order to pair the async calls with the corresponding brave search calls
      book_title = row['title']
      author = row['author'][0]
      with open("desc_prompt_template.txt", "r", encoding="utf-8") as file:
        prompt = file.read()
      prompt_vars = {"book_title": book_title, "book_author": author}
      prompt = prompt.format(**prompt_vars)
      tasks.append(tg.create_task(anthropic_async_generate(
          prompt=prompt,
          context_query=f'objectively describe the book, "{book_title}", written by {author}',
          params={'max_tokens':2048, 'model':'claude-haiku-5-5'}
      )))
      time.sleep(0.5)

  # Once the 'async with' block exits, all tasks are finished
  results = [t.result() for t in tasks]
  results = pd.DataFrame(results)
  results.to_csv('generated_descriptions.csv')
  print(results)


asyncio.run(main())
