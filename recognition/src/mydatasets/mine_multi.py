import torch
import torchtext
from torch.utils.data import DataLoader
from transformers import BertTokenizer, DataCollatorWithPadding
from torchtext.legacy.data import TabularDataset
import os
import os.path as osp

class MINE_MULTI(object):
    def __init__(self, data_root, bert_model_name='bert-base-chinese', max_length=512):
        self.data_root = data_root
        self.dataset_name = "mine_multi"
        self.max_length = max_length
        self.tokenizer = BertTokenizer.from_pretrained(bert_model_name)
        self._is_data_loaded = False

    def _load_data(self):
        csv_path = osp.join(self.data_root, self.dataset_name, "multi-emotion-train.csv")
        with open(csv_path, 'r') as f:
            header = f.readline().strip().split('\t')
    
        self.train_set, self.test_set = TabularDataset.splits(
            path=osp.join(self.data_root, self.dataset_name),
            format="csv", 
            train="multi-emotion-train.csv", 
            test="multi-emotion-test.csv",
            fields=[
                ('label', self._label_field()),
                ('text', self._text_field())
            ],
            skip_header=True
        )
        self._convert_to_bert_format()

    def _text_field(self):
        def text_preprocess(x):
            return self.tokenizer.encode(
                x,
                add_special_tokens=True, 
                truncation=True,
                max_length=self.max_length
            )
        
        return torchtext.legacy.data.Field(
            use_vocab=False,
            tokenize=text_preprocess,
            preprocessing=lambda x: x[:self.max_length],
            pad_token=self.tokenizer.pad_token_id,
            batch_first=True,
            include_lengths=False
        )

    def _label_field(self):
        return torchtext.legacy.data.LabelField(
            dtype=torch.long,
            preprocessing=lambda x: self._safe_convert_label(x)
        )
        
    def _safe_convert_label(self, x):
        try:
            cleaned = str(x).strip().replace('"', '').replace("'", "")
            return int(cleaned)
        except Exception as e:
            return -1

    def _convert_to_bert_format(self):
        def convert_dataset(dataset):
            converted = [{
                'input_ids': ex.text,
                'attention_mask': [1] * len(ex.text), 
                'label': ex.label,
                'text': self.tokenizer.decode(ex.text, skip_special_tokens=True)
            } for ex in dataset if ex.label != -1] 

            for i in range(min(3, len(converted))):
                sample = converted[i]
                decoded = self.tokenizer.decode(sample['input_ids'], skip_special_tokens=True)    
            return converted

        self.train_set = convert_dataset(self.train_set)
        self.test_set = convert_dataset(self.test_set)
    

    def get_dataloader(self, batch_size=16):
        if not self._is_data_loaded:
            self._load_data()

        collator = DataCollatorWithPadding(
            tokenizer=self.tokenizer,
            padding='longest',
            max_length=self.max_length,
            return_tensors='pt'
        )

        def collate_fn(batch):
            texts = [item['text'] for item in batch]
            collated = collator({
                'input_ids': [torch.tensor(item['input_ids']) for item in batch],
                'attention_mask': [torch.tensor(item['attention_mask']) for item in batch]
            })
            collated['labels'] = torch.tensor([item['label'] for item in batch])
            collated['text'] = texts
            return collated

        return DataLoader(self.train_set, batch_size=batch_size, shuffle=True, collate_fn=collate_fn), \
               DataLoader(self.test_set, batch_size=batch_size, collate_fn=collate_fn)
    
    def show_samples(self, dataset_type='train', num_samples=3):
        """新增样本展示方法"""
        dataset = self.train_set if dataset_type == 'train' else self.test_set
        
        for i in range(min(num_samples, len(dataset))):
            sample = dataset[i]
            decoded_text = self.tokenizer.decode(sample['input_ids'], skip_special_tokens=True)
            
    def get_fields(self):
        """返回与torchtext兼容的字段处理器"""
        class BertVocabWrapper:
            def __init__(self, tokenizer):
                self.stoi = tokenizer.vocab
                self.itos = {v: k for k, v in tokenizer.vocab.items()}
                self.pad_token = tokenizer.pad_token
            def __len__(self):
                return len(self.stoi)

        class BertTextField:
            def __init__(self, tokenizer):
                self.tokenizer = tokenizer
                self.vocab = BertVocabWrapper(tokenizer) 
                self.pad_token = tokenizer.pad_token 
                
            def __len__(self):
                return len(self.vocab) 
            def tokenize(self, text):
                return self.tokenizer.tokenize(text)
                
            def process(self, batch):
                return [self.tokenizer.encode(text, add_special_tokens=True) for text in batch]

        class BertLabelField:
            def __init__(self):
                self.vocab = {
                    'stoi': {'悲伤': 0,'愤怒': 1,'厌恶': 2,'焦虑': 3,'抑郁': 4,'恐惧': 5,'羞愧': 6,'紧张': 7},  
                    'itos': {0: '悲伤',1: '愤怒',2: '厌恶',3: '焦虑',4: '抑郁',5: '恐惧',6: '羞愧',7: '紧张'}
                }
                
            def process(self, batch):
                return torch.tensor([self._safe_convert(label) for label in batch], dtype=torch.long)
            
            def _safe_convert(self, x):
                try:
                    return int(str(x).strip().replace('"', '').replace("'", ""))
                except:
                    return -1

        return (
            BertTextField(self.tokenizer), 
            BertLabelField()                
        )
    
    def get_emb(self, input_ids):
        """embedding获取方法"""
        if input_ids.dim() == 1:
            input_ids = input_ids.unsqueeze(0)
        return self.bert.embeddings(input_ids)