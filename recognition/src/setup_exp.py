import os
import os.path as osp
from tools.utils import makedirs, set_seed
import json


def init_dataset_model_settings(args):
    if args.dataset in ["mine_multi"] and args.arch in ["bert_multi"]:
        args.model_kwargs = {
            "hidden_size": 768,        
            "num_hidden_layers": 12,   
            "num_attention_heads": 12, 
            "device": 0,
            "max_length": 512,
            "output_dim": 8           
        }
        args.dataset_kwargs = {}
        args.task = "logistic_regression_bert_multi"
    else:
        raise NotImplementedError(f"[Undefined] Dataset: {args.dataset}, Model: {args.arch}")