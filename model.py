import torch
import torch.nn as nn
from torch.nn import functional as F

from GPT.train import vocab_size

torch.manual_seed(42)
vocab_sizes = vocab_size
class BigramLanguageModel(nn.Module):
    def __init__(self,vocal_size):
        super().__init__()
        self.token_embedding_table=nn.Embedding(vocal_size,vocal_size)
    def forward(self,idx,targets):
        logits=self.token_embedding_table(idx)
        return logits
m=BigramLanguageModel(vocab_sizes)
out=m(xb,yb)

