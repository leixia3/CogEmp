import os
import re
import argparse
import torch
import numpy as np
from tools.utils import set_seed
set_seed(0)

# packages for computing harsanyi
from harsanyi import AndHarsanyi, AndBaselineSparsifier
from harsanyi.init_baseline_values import pad_baseline_nlp_bert, calc_word_emb_std_bert

# for models & datasets used
import models.nlp as models
from mydatasets import get_dataset
from setup_exp import init_dataset_model_settings
from transformers import BertTokenizer, BertForSequenceClassification

# for label & max_combination
import json
from pathlib import Path
import ast

def parse_args():
    '''
    load args
    '''
    parser = argparse.ArgumentParser(description='Recognition')
    parser.add_argument('--input-file', type=str,help='Path to input content file')
    parser.add_argument('--data-root', default='../data')
    parser.add_argument("--dataset", default="mine_multi", type=str)
    parser.add_argument("--arch", default="bert_multi", type=str)
    
    return parser.parse_args()

args = parse_args()
with open(args.input_file, 'r', encoding='utf-8') as f:
    sentence_str = f.read().strip()
    try:
        sentences = ast.literal_eval(sentence_str)
        assert isinstance(sentences, list)
    except (SyntaxError, ValueError, AssertionError) as e:
        sentences = sentence_str
init_dataset_model_settings(args)

# load dataset
mine = get_dataset(args.data_root, args.dataset, **args.dataset_kwargs)
TEXT, LABEL = mine.get_fields()
train_loader, test_loader = mine.get_dataloader(batch_size=1)

# load model
net = models.__dict__[args.arch](
    model_kwargs=args.model_kwargs
).cuda()
ckpt_path = f"../saved-models/model.pt"
net.load_state_dict(
    torch.load(ckpt_path, map_location=torch.device('cuda' if torch.cuda.is_available() else 'cpu'))
)
net.to_eval_mode()

# Load baseline value configs
single_baseline_vector = pad_baseline_nlp_bert(net, vocab=TEXT)
word_emb_std = calc_word_emb_std_bert(net, vocab=TEXT)

bound_threshold = 0.1
min_baseline_vector = single_baseline_vector - bound_threshold * word_emb_std
max_baseline_vector = single_baseline_vector + bound_threshold * word_emb_std

# Define the mask function
def masked_input_fn(input_embs, baselines, S_list):
    assert input_embs.shape[0] == 1
    assert baselines.shape[0] == 1
    batch_size = len(S_list)

    input_embs_batch = input_embs.expand(batch_size, input_embs.shape[1], input_embs.shape[2]).clone()
    baselines_batch = baselines.expand(batch_size, input_embs.shape[1], input_embs.shape[2]).clone()
    mask = torch.zeros_like(input_embs_batch, device=input_embs.device)

    for i, S in enumerate(S_list):
        mask[i, S] = 1.
    return mask * input_embs_batch + (1 - mask) * baselines_batch

# cal_harsanyi
def cal_harsanyi(original_sentence, label_sub=None):
    sentence = str(original_sentence)
    
    cleaned_chars = []
    for idx, char in enumerate(sentence):
        try:
            ord(char)
            cleaned_chars.append(char)
        except TypeError:
            cleaned_chars.append("[INVALID]")
    cleaned_sentence = "".join(cleaned_chars)
    
    max_char_length = TEXT.tokenizer.model_max_length * 4
    cleaned_sentence = cleaned_sentence[:max_char_length]
    sentence = cleaned_sentence[:10] if len(cleaned_sentence) > 10 else cleaned_sentence
    
    words = TEXT.tokenize(sentence)[:TEXT.tokenizer.model_max_length-2]
    text_ids = [[TEXT.vocab.stoi[word] for word in words]]
    input = torch.LongTensor(text_ids).cuda()
    input_length = torch.LongTensor([len(a) for a in text_ids])

    attention_mask = (input != TEXT.vocab.stoi[TEXT.pad_token]).long().cuda()
    encoded_input = {
        'input_ids': input,  
        'attention_mask': attention_mask 
    }
    encoded_input = {k: v.cuda() if isinstance(v, torch.Tensor) else v for k, v in encoded_input.items()}

    if label_sub is None:
        with torch.no_grad():
            logits = net(cleaned_sentence)
        pred_label = torch.argmax(logits).item()
        label = LABEL.vocab['itos'][pred_label]
    else:
        label = label_sub
        pred_label = LABEL.vocab['stoi'][label_sub]
    
    label2text = {
        'negative': 'negative sentiment', 
        'positive': 'positive sentiment' 
    }

    with torch.no_grad():
        input_emb = net.get_emb_old(input)

    baseline_init = single_baseline_vector.repeat(1, input_length.item(), 1)
    baseline_max = max_baseline_vector.repeat(1, input_length.item(), 1)
    baseline_min = min_baseline_vector.repeat(1, input_length.item(), 1)

    selected_dim = "gt-log-odds"
    calculator = AndHarsanyi(
        model=lambda x: net.emb2out(x, encoded_input),
        selected_dim=selected_dim,
        x=input_emb,
        baseline=baseline_init,
        y=pred_label,
        all_players=list(range(input_length.item())),
        mask_input_fn=masked_input_fn,
        verbose=0
    )
    calculator.attribute()
    masks = sparsifer.get_masks()
    interactions = sparsifer.get_interaction()
    rewards = sparsifer.get_rewards()
    
    return masks, interactions, rewards, label, words

# Coarse-grained causal sentence detection
harsanyi_outputs = []
labels = []
filler_words = [
    '啊', '呀', '呢', '嘛', '吧', '呃', '嗯', '哇', '欸', '嘿', '哈', '哎呀', '哎呦', '哼', '唉',
    '你好', '您好', '请问', '在吗', '很高兴认识你', '早上好', '晚上好', '辛苦了', '打扰了', '心理咨询师', '医生'
]
pattern = re.compile('|'.join(re.escape(word) for word in filler_words))

def clean_sentence(text):
    cleaned = pattern.sub('', text)
    return re.sub(r'\s+', '', cleaned)
cleaned_sentences = [clean_sentence(s) for s in sentences]
sentences = cleaned_sentences

for raw_sentence in sentences:
    sentence = str(raw_sentence)
    _, _, rewards, label, _ = cal_harsanyi(sentence)
    harsanyi_outputs.append(rewards.cpu().numpy())
    labels.append(label) 

final_outputs = []
for rewards in harsanyi_outputs:
    if isinstance(rewards, torch.Tensor):
        max_score = torch.max(rewards).cpu().item()
    else:
        max_score = np.max(rewards)
    final_outputs.append(max_score)
sentence_scores_labels = list(zip(sentences, final_outputs, labels))
sorted_sentences = sorted(sentence_scores_labels, key=lambda x: x[1], reverse=True)

# Get label_entire
sentences_all = ''.join(sentences)
print(sentences_all)
with torch.no_grad():
    logits = net(sentences_all)
pred_label = torch.argmax(logits).item()
label_entire = LABEL.vocab['itos'][pred_label]
print("\n Harsanyi result of causal sentence")
max_sentence = sorted_sentences[0]
print("max_sentence:", max_sentence[0], "Score:", max_sentence[1], "Label:", max_sentence[2])
cause_sentence = max_sentence

# Split causal sentence into clauses
def split_subsentences(text, split_chars):
    def count_chinese(s):
        return sum(1 for c in s if '\u4e00' <= c <= '\u9fff')

    subsentences = []
    start = 0
    for i, char in enumerate(text):
        if char in split_chars:
            end = i
            subsentence = text[start:end].strip()
            chinese_count = count_chinese(subsentence)
            if subsentence and chinese_count > 3:
                subsentences.append(subsentence)
            start = end + 1

    if start < len(text):
        subsentence = text[start:].strip()
        chinese_count = count_chinese(subsentence)
        if subsentence and chinese_count > 3:
            subsentences.append(subsentence)
    return subsentences

# Fine-grained causal sentence detection
sub_harsanyi_outputs = []
split_chars = ['，', '。', '！', '？']
subsentences = split_subsentences(cause_sentence[0], split_chars)
label_sub = cause_sentence[2]
for subsentence in subsentences:
    _, _, rewards, _, _ = cal_harsanyi(subsentence, label_sub)
    sub_harsanyi_outputs.append(rewards.cpu().numpy()) 
sub_final_outputs = []
for rewards in sub_harsanyi_outputs:
    if isinstance(rewards, torch.Tensor):
        score_sum = torch.max(rewards).cpu().item()
    else:
        score_sum = np.max(rewards)
    sub_final_outputs.append(score_sum)
sub_sentence_scores = list(zip(subsentences, sub_final_outputs))
sorted_subsentences = sorted(sub_sentence_scores, key=lambda x: x[1], reverse=True)
print("\n Harsanyi result of causal subsentence")
max_sentence = sorted_subsentences[0]
print("max_sentence:", max_sentence[0], "Score:", max_sentence[1])
key_combination = max_sentence[0]

# Save the labels 
param_path = "../../comprehension/params_reg.json"
with open(param_path, 'w', encoding='utf-8') as f:
    json.dump({
        'label': label_entire,
        'cause': key_combination
    }, f, ensure_ascii=False)