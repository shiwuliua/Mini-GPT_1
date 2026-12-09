from pathlib import Path
import torch
import torch.nn as nn
from torch.nn import functional as F


batch_size = 64
block_size = 256
max_iters = 5000
eval_interval = 500
learning_rate = 3e-4

n_embd = 384
n_head = 6
n_layer = 6

dropout = 0.2
eval_iters = 200

device = 'cuda' if torch.cuda.is_available() else 'cpu'
torch.manual_seed(1337)
BASE_DIR = Path(__file__).resolve().parent
with open(BASE_DIR / 'input.txt', 'r', encoding='utf-8') as f:
    text = f.read()

chars=sorted(list(set(text)))

vocab_size=len(chars)



stoi={ch:i for i,ch in enumerate(chars)}
itos={i:ch for i,ch in enumerate(chars)}
encode=lambda s:[stoi[c] for c in s]
decode=lambda l:''.join(itos[i]for i in l)


data=torch.tensor(encode(text),dtype=torch.long)

n=int(0.9*len(data))
train_data=data[:n]
val_data=data[n:]




def get_batch(split):
    datas=train_data if split=="train" else val_data
    ix=torch.randint(len(datas)-block_size,(batch_size,))
    x=torch.stack([datas[i:i+block_size] for i  in ix])
    y=torch.stack([datas[i+1:i+block_size+1]for i in ix])
    x,y=x.to(device),y.to(device)

    return x,y
@torch.no_grad()#不需要反向传播
def estimate_loss():
    out={}
    model.eval()
    for split in ['train','val']:
        losses=torch.zeros(eval_iters)
        for k in range(eval_iters):
            X,Y=get_batch(split)
            logits,loss=model(X,Y)
            losses[k]=loss.item()
        out[split]=losses.mean()
    model.train()
    return out



class Head(nn.Module):
    def __init__(self,head_size):
        super().__init__()
        self.key=nn.Linear(n_embd,head_size,bias=False)
        self.query=nn.Linear(n_embd,head_size,bias=False)
        self.value=nn.Linear(n_embd,head_size,bias=False)
        self.register_buffer('trill',torch.tril(torch.ones(block_size,block_size)))#因果编码 这个 Mask 注册为模型的缓冲区。 不参与梯度训练
        self.dropout=nn.Dropout(dropout)
    def forward(self,x):
        B,T,C=x.shape
        k=self.key(x)
        q=self.query(x)
        wei = q @ k.transpose(-2, -1) * k.shape[-1]**-0.5#假设k.shape=(32,8,32) k.transpose(-2, -1).shape = (32, 32, 8) k的转置 wei.shape = (32, 8, 8)
        wei=wei.masked_fill(self.trill[:T,:T] == 0,float('-inf'))#这样就彻底禁止了当前位置关注未来。
        wei=F.softmax(wei,dim=-1)#dim=-1 意味着在最后一个维度，也就是 Key 对应的序列位置上进行 Softmax。
        wei=self.dropout(wei)

        v=self.value(x)
        out=wei@v
        return out

class MultiHeadAttention(nn.Module):
    def __init__(self,num_heads,head_size):
        super().__init__()
        self.heads=nn.ModuleList([Head(head_size) for  _ in range(num_heads)])
        self.proj=nn.Linear(n_embd,n_embd)#我不仅要决定从别人那里获取什么信息，还要决定获取到的信息应该怎样修改我自己。
        self.dropout = nn.Dropout(dropout)
    def forward(self,x):

        out=torch.cat([h(x) for h in self.heads],dim=-1)
        out=self.proj(out)#
        out = self.dropout(out)
        return out
    
class FeedForward(nn.Module):
    def __init__(self,n_embd):
        super().__init__()

        self.net=nn.Sequential(
            nn.Linear(n_embd,4*n_embd),
            nn.ReLU(),
            nn.Linear(4*n_embd, n_embd),#无论这个 FFN 怎么学习，它都无法通过自己的残差分支，把原始向量的第一个数值从 2 减少到 0。 负向更新
            nn.Dropout(dropout)
        )
        
    def forward(self,x):
        return self.net(x)

class Block(nn.Module):
    def __init__(self,n_embd,n_head):
        super().__init__()
        head_size=n_embd//n_head
        self.sa=MultiHeadAttention(n_head,head_size)
        self.ffwd=FeedForward(n_embd)
        self.ln1=nn.LayerNorm(n_embd)
        self.ln2=nn.LayerNorm(n_embd)
    def forward(self,x):
        x=x+self.sa(self.ln1(x))
        x=x+self.ffwd(self.ln2(x))
        return x
class BigramLanguageModel(nn.Module):

    def __init__(self):
        super().__init__()

        self.token_embedding_table = nn.Embedding(
            vocab_size, n_embd
        )
        self.position_embedding_table=nn.Embedding(block_size,n_embd)
        self.blocks = nn.Sequential(
            *[Block(n_embd, n_head=n_head)
            for _ in range(n_layer)]
        )
        self.ln_f=nn.LayerNorm(n_embd)
        self.lm_head=nn.Linear(n_embd,vocab_size)#下一个 Token 应该是词表中的哪一个？ 映射出32 65 一个token对应一个词表中的词向量，进行线性层投影

    def forward(self, idx, targets=None):
        B,T=idx.shape

        tok_emb=self.token_embedding_table(idx)
        pos_emb=self.position_embedding_table(torch.arange(T,device=idx.device))
        x=tok_emb+pos_emb  #广播机制 自动相加成一样的维度 B T C
        x=self.blocks(x)
        x=self.ln_f(x)
        logits = self.lm_head(x)  # B, T, C #logits.shape = (32, 8, 65)

        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape

            loss = F.cross_entropy(
                logits.reshape(B*T, C),
                targets.reshape(B*T)
            )

        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens):

        for _ in range(max_new_tokens):

            idx_cond=idx[:,-block_size:]
            
            logits, loss = self(idx_cond)


            logits = logits[:, -1, :]#logits.shape = (1, 3, 64)  :	取所有 Batch  -1	只取最后一个 Token 的位置  :	取所有词表类别的分数

            probs = F.softmax(logits, dim=-1)#表示在最后一个维度上进行 Softmax，也就是在词表的所有候选 Token 之间计算概率。

            idx_next = torch.multinomial(probs, num_samples=1)
 
            idx = torch.cat((idx, idx_next), dim=1)

        return idx

model=BigramLanguageModel()
m=model.to(device)



optimizer=torch.optim.AdamW(model.parameters(),lr=learning_rate)


for iter in range(max_iters):
    if iter % eval_interval == 0:
        losses=estimate_loss()#估算损失 计算多个批次的平均损失
        print(f"step {iter}: train  loss {losses['train']:.4f},val loss {losses['val']:.4f}")
    xb,yb=get_batch('train')
    logits,loss=model(xb,yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
print(device)
model.eval()  # 生成之前关闭 Dropout
context =torch.zeros((1,1),dtype=torch.long,device=device)
print(decode(
    m.generate(context, max_new_tokens=500)[0].tolist()
))