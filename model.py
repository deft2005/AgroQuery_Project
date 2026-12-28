"""Arsitektur dan encoding untuk dua recurrent neural networks."""
from collections import Counter
import torch
from torch import nn
from prepare import clean

def vocabulary(texts, limit=12000):
    counter=Counter(word for text in texts for word in text.split())
    return {word:i+2 for i,(word,_) in enumerate(counter.most_common(limit-2))}

def encode(text, vocab, size=24):
    ids=[vocab.get(w,1) for w in clean(text).split()[:size]]
    return ids+[0]*(size-len(ids))

class QueryNet(nn.Module):
    def __init__(self, kind, vocab_size, classes, embed=48, hidden=48, dropout=.2):
        super().__init__()
        self.embedding=nn.Embedding(vocab_size,embed,padding_idx=0)
        cls={'LSTM':nn.LSTM,'GRU':nn.GRU}[kind]
        self.recurrent=cls(embed,hidden,batch_first=True)
        self.dropout=nn.Dropout(dropout)
        self.fc=nn.Linear(hidden,classes)

    def forward(self,x):
        y,_=self.recurrent(self.embedding(x))
        last=(x!=0).sum(1).clamp(min=1)-1
        z=y[torch.arange(x.size(0),device=x.device),last]
        return self.fc(self.dropout(z))
