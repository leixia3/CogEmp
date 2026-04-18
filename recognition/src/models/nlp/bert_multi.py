import time
import math
import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.autograd as autograd
from transformers import BertModel, BertTokenizer, BertConfig
from transformers import AutoTokenizer, BertForSequenceClassification
from argparse import Namespace



class Bert(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.device = torch.device("cuda", args.device)
        self.config = BertConfig.from_pretrained("bert-base-chinese", output_hidden_states=True, output_attentions=True)
        self.bert = BertModel.from_pretrained("bert-base-chinese", config=self.config)
        self.tokenizer = BertTokenizer.from_pretrained('bert-base-chinese')
        
        self.max_length = args.max_length
        self.classifier = nn.Sequential(
            nn.Linear(768, 256),
            nn.GELU(),
            nn.Dropout(p=0.6), 
            nn.LayerNorm(256),
            nn.Linear(256, 64),
            nn.GELU(),
            nn.Dropout(p=0.3),
            nn.LayerNorm(64),
            nn.Linear(64, 8)
        )
        self._init_weights()
        
    def _init_weights(self):
        """初始化全连接层权重"""
        for module in self.classifier:
            if isinstance(module, nn.Linear):
                nn.init.xavier_normal_(module.weight)
                nn.init.constant_(module.bias, 0.1)
                
    def _init_classifier_weights(self):
        """分层初始化分类器权重"""
        for i, layer in enumerate(self.classifier):
            if isinstance(layer, nn.Linear):
                if i == 0:
                    nn.init.kaiming_normal_(layer.weight, mode='fan_out', nonlinearity='gelu')
                elif i == 4:
                    nn.init.xavier_normal_(layer.weight, gain=nn.init.calculate_gain('gelu'))
                else:
                    nn.init.normal_(layer.weight, mean=0.0, std=0.02)
                nn.init.constant_(layer.bias, 0.1)
            

    def forward(self, x):
        encoded_input = self.tokenizer(
            x, 
            return_tensors='pt', 
            padding='max_length', 
            max_length=self.args.max_length,
            truncation=True,
            return_attention_mask=True
        ).to(self.device)

        output = self.bert(**encoded_input)
        last_hidden_state = output.last_hidden_state 
        cls_embedding = last_hidden_state[:, 0, :]
        
        logits = self.classifier(cls_embedding)
        return logits
    
    def get_emb(self, text, length_tensor=None):
        encoded_input = self.tokenizer(text, return_tensors='pt', padding=True, max_length=self.max_length,
                                       truncation=True, add_special_tokens=False).to(self.device)
        lengths = torch.sum(encoded_input['attention_mask'], dim=1)
        output = self.bert(**encoded_input)
        embedding_output = output[2][0]
        return embedding_output
    
    def emb2out_old(self, embedding_output, encoded_input):
        
        extended_attention_mask = self.bert.get_extended_attention_mask(encoded_input['attention_mask'],
                                                                        encoded_input['input_ids'].shape,
                                                                        self.device)
        embedding_output=embedding_output.to(self.device)
        extended_attention_mask=extended_attention_mask.to(self.device)
        encoder_outputs = self.bert.encoder(embedding_output, attention_mask=extended_attention_mask,
                                            output_attentions=self.bert.config.output_attentions,
                                            output_hidden_states=self.bert.config.output_hidden_states)
        sequence_output = encoder_outputs[0]
        pooled_output = self.bert.pooler(sequence_output)
        outputs = (sequence_output, pooled_output,) + encoder_outputs[1:]
        
        fc_drop = outputs[1]
        fc_elu = F.elu(self.fc_e1(fc_drop))
        fc = F.softmax(self.fc_e2(fc_elu), dim=-1)
        return torch.diff(fc, dim=1)
    
    def emb2out(self, embedding_output, encoded_input):
        
        extended_attention_mask = self.bert.get_extended_attention_mask(encoded_input['attention_mask'],
                                                                        encoded_input['input_ids'].shape,
                                                                        self.device)
        embedding_output = embedding_output.to(self.device)
        extended_attention_mask = extended_attention_mask.to(self.device)
        encoder_outputs = self.bert.encoder(embedding_output,attention_mask=extended_attention_mask,
                                            output_attentions=self.bert.config.output_attentions,
                                            output_hidden_states=self.bert.config.output_hidden_states)
        sequence_output = encoder_outputs[0]
        pooled_output = self.bert.pooler(sequence_output)
        outputs = (sequence_output, pooled_output,) + encoder_outputs[1:]
        cls_embedding = outputs[1]
        logits = self.classifier(cls_embedding)
        probs = F.softmax(logits, dim=-1)
        return torch.diff(probs, dim=1)
    
    def get_emb_old(self, text, length_tensor=None):
        embedded = self.bert.embeddings(text)
        return embedded
    
    def to_eval_mode(self):
        self.eval()
        self.bert.train()
        
def bert_multi(model_kwargs):
    arg = Namespace(**model_kwargs)
    return Bert(args = arg)
