from FlagEmbedding import FlagModel
import pandas as pd
import os
import json
from pathlib import Path
import re
import ast

# Load recognition module labels
def load_recognition_params():
    current_dir = Path(__file__).parent
    param_path = current_dir / "params_reg.json"
    try:
        with open(param_path, 'r', encoding='utf-8') as f:
            params = json.load(f)
            return params.get('label'), params.get('cause')
    except Exception as e:
        print(f"Failed to load parameters: {str(e)}")
        return None, None     
label, cause = load_recognition_params()
print(f"Successfully loaded parameters -> Label: {label} | Cause: {cause}")

# Load corpus
corpus = []
corpus_path = './corpus'
path = Path(corpus_path)
txt_files = sorted([f for f in path.glob('*.txt') if f.is_file()])
for txt_file in txt_files:
    with open(txt_file, 'r', encoding='utf-8') as f:
        content = f.read().strip()
        corpus.append(f'"{content}"')
query_components = [label, cause]

# Text -> Embedding
model = FlagModel('BAAI/bge-large-zh-v1.5',
                  query_instruction_for_retrieval="为这个句子生成表示以用于检索相关文章：",
                  use_fp16=True)
component_embeddings = [model.encode(q) for q in query_components]
query_embedding = sum(component_embeddings) / len(component_embeddings)
corpus_embeddings = model.encode(corpus)

# Weighted hybrid retrieval strategy
sim_scores = query_embedding @ corpus_embeddings.T
emotion_scores = component_embeddings[0] @ corpus_embeddings.T
cause_scores = component_embeddings[1] @ corpus_embeddings.T
sim_scores = 0.4*sim_scores + 0.2*emotion_scores + 0.4*cause_scores

# Ranking
sorted_indices = sorted(range(len(sim_scores)), key=lambda k: sim_scores[k], reverse=True)
top_k = sorted_indices[:3]
for rank, idx in enumerate(top_k, 1):
    print(f"[Rank {rank}] Score {sim_scores[idx]:.3f}: \"{corpus[idx]}\"") 
best_index = top_k[0]
print(f"\nBest Match: \"{corpus[best_index]}\"")

# Extract labels of the best match case
def extract_field(text, field_name):
    pattern = rf"{field_name}:\s*(\[.*?\])"
    match = re.search(pattern, text)
    return ast.literal_eval(match.group(1)) if match else []
sample = corpus[best_index]
topic = extract_field(sample, '案例类别')[0] 
strategy = extract_field(sample, '运用的技术')[0]
param_path = "../params_bge.json"
with open(param_path, 'w', encoding='utf-8') as f:
    json.dump({
        'emotion': label,
        'cause': cause,
        'topic': topic,
        'strategy': strategy
    }, f, ensure_ascii=False)




