from vllm import LLM, SamplingParams
import pandas as pd

def evaluate(df:pd.DataFrame, prompt_template_path:str):
  # number 1 for consumer level users, from an official repo, on openllm leaderboard at time of writing

  llm = LLM(model="microsoft/Phi-4-mini-instruct", trust_remote_code=True)

  with open(prompt_template_path, "r", encoding="utf-8") as file:
    prompt = file.read()
    prompt_vars = {}
    prompt = prompt.format(**prompt_vars)

  messages = [
      {"role": "user", "content": prompt}
  ]

  sampling_params = SamplingParams(
    max_tokens=2,
    temperature=0.0,
  )

  output = llm.chat(messages=messages, sampling_params=sampling_params)
  print(output[0].outputs[0].text)