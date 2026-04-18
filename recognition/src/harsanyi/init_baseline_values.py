import torch

# ==================
#       NLP
# ==================
def pad_baseline_nlp_bert(model, vocab):
    device = next(model.parameters()).device
    vocab = model.tokenizer.get_vocab()
    pad_idx = model.tokenizer.convert_tokens_to_ids("[PAD]")
    with torch.no_grad():
        tensor = torch.LongTensor([[pad_idx]]).to(device)
        baseline_value = model.get_emb_old(tensor)
    return baseline_value

def calc_word_emb_std_bert(model, vocab):
    device = next(model.parameters()).device
    vocab_size = len(vocab)
    tensor = torch.LongTensor([list(range(vocab_size))]).to(device).unsqueeze(0)
    with torch.no_grad():
        embeddings = model.get_emb_old(tensor).squeeze(0)
    return torch.std(embeddings, dim=1, keepdim=True)