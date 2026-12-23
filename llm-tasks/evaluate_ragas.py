import asyncio
import gc
import torch
import ast
import sys
import pandas as pd
from tqdm import tqdm
from openai import AsyncOpenAI
from ragas.llms import llm_factory
from ragas.metrics.collections import (
    Faithfulness,          # Checks if description stays true to source specs
    SemanticSimilarity,    # Compares against a reference description if available
    DomainSpecificRubrics  # Custom overall quality rubric    
)
from ragas.metrics import DiscreteMetric # Custom freeform metric prompt with discrete output
from ragas.embeddings import HuggingFaceEmbeddings
# from transformers import BitsAndBytesConfig

class RagasEvaluator:
    def __init__(
        self,
        base_url: str = "http://localhost:8000/v1",
        api_key: str = "not-needed",
        model_name: str = "microsoft/Phi-4-mini-instruct",
        embedding_model: str = "Qwen/Qwen3-Embedding-4B"
    ):
        self.base_url = base_url
        self.api_key = api_key
        self.model_name = model_name
        self.embedding_model_name = embedding_model

    async def evaluate_semantic_similarity(self, df: pd.DataFrame) -> pd.DataFrame:
        """Phase 1: Loads embedding model, computes similarity, then unloads it completely from VRAM."""
        print("--- Phase 1: Running Semantic Similarity (Embedding Model Loaded) ---")
        
        # 1. Load Embedding Model into VRAM (Native FP16/BF16)
        # bnb_config = BitsAndBytesConfig(
        #     load_in_8bit=True
        # )
        evaluator_embeddings = HuggingFaceEmbeddings(
            self.embedding_model_name,
            # model_kwargs={
            #     "quantization_config": bnb_config,
            #     "device_map": "auto"
            # }
        )
        similarity_metric = SemanticSimilarity(embeddings=evaluator_embeddings)

        # 2. Compute scores row by row
        similarities = []
        for _, row in tqdm(df.iterrows(), total=df.shape[0]):
            score_obj = await similarity_metric.ascore(
                response=row["response"],
                reference=row["reference"]
            )
            similarities.append(score_obj.value)

        df["semantic_similarity"] = similarities

        # 3. Explicitly delete and purge embedding model from memory and VRAM
        del similarity_metric
        del evaluator_embeddings
        gc.collect()
        torch.cuda.empty_cache()
        print("--- Embedding model unloaded and VRAM cleared ---")
        
        return df

    async def evaluate_llm_metrics(self, df: pd.DataFrame) -> pd.DataFrame:
        """Phase 2: Evaluates LLM metrics via vllm server (Embeddings are out of memory)."""
        print("--- Phase 2: Running LLM Metrics (vLLM / Phi-4-mini) ---")
        
        client = AsyncOpenAI(base_url=self.base_url, api_key=self.api_key)
        evaluator_llm = llm_factory(
            model=self.model_name, provider="openai", client=client, temperature=0.0,
            max_tokens=16384,
        )

        faithfulness_metric = Faithfulness(llm=evaluator_llm)
        overall_quality_metric = DomainSpecificRubrics(
            llm=evaluator_llm,
            rubrics={
                "score1_description": "Completely inaccurate, incoherent, or fails to address the prompt.",
                "score2_description": "Major factual errors, missing key information, or poor structure.",
                "score3_description": "Addresses the prompt adequately but lacks depth or clarity.",
                "score4_description": "Accurate, clear, and well-structured with only minor omissions.",
                "score5_description": "Comprehensive, accurate, clearly written, and fully fulfills all aspects.",
            },
        )
        # Create clarity scorer (0-10 scale)
        clarity_metric = DiscreteMetric(
            name="clarity",
            allowed_values=list(range(0, 11)),  # 0 to 10
            prompt="""Rate the quality of the response on a scale of 0-10.
              0 = Very unclear, confusing
              5 = Moderately clear
              10 = Perfectly clear and easy to understand

              Response: {response}

              Respond with only the number (0-10).""",
        )

        faithfulness_scores = []
        quality_scores = []
        quality_reasons = []
        clarity_scores = []

        for _, row in tqdm(df.iterrows(),total=df.shape[0]):
            async with asyncio.TaskGroup() as tg:
                t1 = tg.create_task(faithfulness_metric.ascore(
                    user_input=row["user_input"],
                    response=row["response"],
                    retrieved_contexts=row["retrieved_contexts"]
                ))
                t2 = tg.create_task(clarity_metric.ascore(
                    user_input=row["user_input"],
                    response=row["response"],
                    retrieved_contexts=row["retrieved_contexts"],
                    llm=evaluator_llm
                ))
                t3 = tg.create_task(overall_quality_metric.ascore(
                    user_input=row["user_input"],
                    response=row["response"]
                ))

            faithfulness_scores.append(t1.result().value)
            clarity_scores.append(t2.result().value)
            quality_scores.append(t3.result().value)
            quality_reasons.append(t3.result().reason)

        df["faithfulness"] = faithfulness_scores
        df["clarity_score"] = clarity_scores
        df["overall_quality_score"] = quality_scores
        df["overall_quality_reason"] = quality_reasons

        return df

    async def evaluate(self, df: pd.DataFrame) -> pd.DataFrame:
        """Orchestrates the split evaluation phases sequentially with a manual pause in between."""
        df_copy = df.copy()
        
        # Phase 1: Embeddings
        df_copy = await self.evaluate_semantic_similarity(df_copy)
        
        # Interactive Pause for Server Management
        print("\n" + "="*50)
        print("PAUSED: Phase 1 complete. Embedding model is unloaded.")
        print("Action required: Stop/start your vLLM server for Phi-4 if needed.")
        print("="*50)
        
        # input() is blocking, giving you time to manage the server state
        await asyncio.to_thread(input, "Press [Enter] to start Phase 2 (LLM Evaluation), make sure to click on the blinking cursor if this is running in a jupyter cell...: ")
        
        # Phase 2: LLM Metrics
        df_copy = await self.evaluate_llm_metrics(df_copy)
        
        return df_copy




# ====================================================
# Util Function for Prepping Generated Output for Eval
# ====================================================

import os
import json
from utils import *

'''
Ragas expected format:
df = pd.DataFrame({
    "user_input": ["What causes seasonal changes on Earth?"],
    "response": ["Seasons are caused by the 23.5-degree tilt of Earth's rotational axis."],
    "retrieved_contexts": [["Earth's axial tilt of approximately 23.5 degrees causes seasons."]],
    "reference": ["Earth's 23.5-degree axial tilt causes the seasons."]
})
'''

def prep_for_ragas_evaluation(df:pd.DataFrame, hpl_full:pd.DataFrame):
  '''
  Expects: df, a dataframe with idx, message_text, prompts cols as outputted from claude api description generation code
  hpl_full, a dataframe with hpl_idx and description values for the corresponding idx values
  Assumes: grounding_records holds the json objects of web search grounding snippets for each idx value
  returns: df, the input dataframe with added user_input, response, retrieved_contexts, reference cols as expected by Ragas
  '''
  def lookup_grounding_record(id):
    dir = os.path.dirname(os.getcwd())+'/grounding_records'
    for filename in os.listdir(dir):
      if filename.startswith(str(id)):
        with open(os.path.join(dir, filename), 'r', encoding="utf-8") as f:
          grounding = json.load(f)['grounding']
    grounding = [str(i) for i in grounding['generic']] # generic contains the lists of url, title, snippet dicts. generic because its the general web search endpoint, as opposed to map/place, so "map" should be empty
    return grounding

  df['user_input'] = df['prompts'].apply(lambda x: x.split('[Task]')[-1])
  df.rename(columns={'message_text':'response'}, inplace=True)
  df['retrieved_contexts'] = df['idx'].apply(lambda x: [lookup_grounding_record(x)])
  df['reference'] = df['idx'].apply(lambda x: clean_description(hpl_full[hpl_full['hpl_index']==int(x.split('__')[0])].iloc[0]['description']))

  return df[['user_input', 'response', 'retrieved_contexts', 'reference']]



# ==========================================
# Example Usage
# ==========================================
async def main():
    evaluator = RagasEvaluator(
        base_url="http://localhost:8000/v1", 
        model_name="microsoft/Phi-4-mini-instruct",
        embedding_model="Qwen/Qwen3-Embedding-4B" # "BAAI/bge-small-en-v1.5"
    )
    
    if len(sys.argv) <= 1: # if theres no file specified, use quick test data
      df = pd.DataFrame({
          "user_input": ["What causes seasonal changes on Earth?"],
          "response": ["Seasons are caused by the 23.5-degree tilt of Earth's rotational axis."],
          "retrieved_contexts": [["Earth's axial tilt of approximately 23.5 degrees causes seasons."]],
          "reference": ["Earth's 23.5-degree axial tilt causes the seasons."]
      })


    else: # if theres a file specified
      filename = sys.argv[1]
      df = pd.read_csv(filename, index_col=0)
      df['retrieved_contexts'] = df['retrieved_contexts'].apply(lambda x: ast.literal_eval(x))
      df['retrieved_contexts'] = df['retrieved_contexts'].apply(lambda x: [str(i) for i in x])

    scored_df = await evaluator.evaluate(df)
    if len(sys.argv) > 1:
      output_file = filename[:-4] + '__scored-output.csv'
    else:
      output_file = './data/ragas_example_usage_scored-output.csv'
    scored_df.to_csv(output_file)
    print(scored_df)

if __name__ == "__main__":
    asyncio.run(main())