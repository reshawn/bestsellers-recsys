
import os
import asyncio
import requests
import anthropic
import json
import pandas as pd
from anthropic import AsyncAnthropic, DefaultAioHttpClient, transform_schema
from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
from anthropic.types.messages.batch_create_params import Request
from dotenv import load_dotenv
load_dotenv() # load .env with keys
os.environ['ANTHROPIC_API_KEY'] = os.getenv('ANTHROPIC_API_KEY') # set env key for client

async def anthropic_async_generate(prompt, context_query, params) -> str:
    '''
    input: prompt (str), params (dict)
    example: prompt = 'hello'
    params = {max_tokens:2048, model:claude-haiku-5-5}
    '''
    context = brave_context_search(context_query)
    prompt = f"[Context] \n {context['grounding']} \n\n" + prompt

    async with AsyncAnthropic(
        api_key=os.getenv("ANTHROPIC_API_KEY"),
        http_client=DefaultAioHttpClient(),
    ) as client:
        message = await client.messages.create(
            max_tokens=params['max_tokens'],
            messages=[
                {
                    "role": "user",
                    "content": prompt,
                }
            ],
            model=params['model'],
        )
        return message

def anthropic_batch_generate(labels, prompts, params, output_config=None):
  # https://platform.claude.com/docs/en/build-with-claude/batch-processing#how-to-use-the-message-batches-api
  requests = []
  if output_config:
    output_config = {
        "format": {
            "type": "json_schema",
            "schema": transform_schema(output_config),
        }
    }
  for label, prompt in zip(labels, prompts):
    requests.append(
      Request(
            custom_id=label,
            params=MessageCreateParamsNonStreaming(
                model=params['model'],
                **({"output_config": output_config} if output_config is not None else {}), # messy one line but convenient one line for conditionally including the output format when it isnt none. passing None is an error "invalid request, output_config input does not match the expected shape. would need to conditionally use anthropic.omit or something like that"
                max_tokens=params['max_tokens'],
                messages=[
                    {
                        "role": "user",
                        "content": prompt,
                    }
                ],
            ),
        )
    )

  client = anthropic.Anthropic()

  message_batch = client.messages.batches.create(
      requests=requests
  )

  print(f'Message batch:{message_batch}')
  return message_batch

def anthropic_batch_check_status(MESSAGE_BATCH_ID):
  client = anthropic.Anthropic()
  message_batch = client.messages.batches.retrieve(MESSAGE_BATCH_ID)
  print(f'Batch processing status: {message_batch.processing_status}')
  print(f'Batch request count statuses: {message_batch.request_counts}')
  # can retrieve the file for download from here for 29 days after completion
  return message_batch.processing_status
  
def anthropic_list_batches():
  client = anthropic.Anthropic()
  for message_batch in client.messages.batches.list(limit=20):
    print(message_batch)

def anthropic_batch_results_to_df(MESSAGE_BATCH_ID):
  client = anthropic.Anthropic()

  results = []
  # Stream results file in memory-efficient chunks, processing one at a time
  for result in client.messages.batches.results(
      MESSAGE_BATCH_ID,
  ):
      outcome = result.result
      match outcome.type:
          case "succeeded":
              print(f"Success! {result.custom_id}")
              text = None
              for block in result.result.message.content:
                if block.type == "text":
                    text = block.text
              results.append({
                  'idx':result.custom_id,
                  'message_content':result.result.message.content,
                  'message_text':text})
          case "errored":
              if outcome.error.error.type == "invalid_request_error":
                  # Request body must be fixed before re-sending request
                  print(outcome.error)
                  print(f"Validation error {result.custom_id}")
              else:
                  # Request can be retried directly
                  print(f"Server error {result.custom_id}")
          case "expired":
              print(f"Request expired {result.custom_id}") 
  return pd.DataFrame(results)

def count_tokens(prompt, params):
  client = anthropic.Anthropic()

  response = client.messages.count_tokens(
      model=params['model'],
      # thinking={"type": "adaptive"},
      messages=[
          {
              "role": "user",
              "content": prompt,
          }],)
  return response.json()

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
