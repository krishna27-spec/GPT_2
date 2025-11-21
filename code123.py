import torch
import torch.nn as nn
from torch.nn import functional as F
import pandas as pd
import numpy as np

#hyperparameters
batch_size = 64
block_size = 256
max_iters = 5000
eval_interval = 500
learning_rate = 3e-4
device = 'cuda' if torch.cuda.is_available() else 'cpu'
eval_iter = 200
n_embed = 384
n_head = 6
n_layer = 6
dropout = 0.2
print(device)

torch.manual_seed(1337)

with open('input.txt','r',encoding='utf-8') as f:
    text = f.read()

#unique characters
chars = sorted(list(set(text))) 
vocab_size = len(chars) 
#mapping
stoi = {ch:i for i,ch in enumerate(chars)} #string to integer
itos = {i:chi for i,chi in enumerate(chars)}#inter to string
encode = lambda s: [stoi[c] for c in s]
decode = lambda l: ''.join([itos[i] for i in l])

#split
data = torch.tensor(encode(text), dtype=torch.long)
n = int(0.9*len(text))
train_data = data[0:n]
val_data = data[n:] 

#data loading
def get_batch(split):
    data = train_data if split == 'train' else val_data
    ix = torch.randint(len(data)-block_size, (batch_size,)) #how many independent sequence will be processs in parallel- random batches in the whole data
    x = torch.stack([data[i:i+block_size] for i in ix])
    y = torch.stack([data[i+1:i+block_size+1] for i in ix])
    x , y = x.to(device), y.to(device)
    return x,y


@torch.no_grad() # to make things efficient
def estimate_loss():
    out = {}
    model.eval()
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iter)
        for k in range(eval_iter):
            X,Y = get_batch(split)
            logits, loss = model(X,Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out


class Head(nn.Module):

    def __init__(self, head_size):
        super().__init__()
        self.key = nn.Linear(n_embed, head_size, bias=False)
        self.query = nn.Linear(n_embed,head_size, bias= False)
        self.value = nn.Linear(n_embed,head_size, bias= False)
        self.register_buffer('trail', torch.tril(torch.ones(block_size,block_size)))

        self.dropout = nn.Dropout(dropout)

    def forward(self,x):
        B,T,C = x.shape
        k = self.key(x)
        q = self.query(x)
        #compute attention
        wei = q@k.transpose(-2,-1) * (C**-0.5) 
        wei = wei.masked_fill(self.trail[:T,:T] == 0, float('-inf'))
        wei = F.softmax(wei, dim= -1)
        wei = self.dropout(wei)
        v = self.value(x)
        out = wei@v
        return out

class MultiHeadAttention(nn.Module):

    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.proj = nn.Linear(head_size*n_head, n_embed)
        self.dropout = nn.Dropout(dropout)
    def forward(self,x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        out = self.dropout(self.proj(out))
        return out
    
class FeedForward(nn.Module):

    def __init__(self, n_embed):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embed,n_embed*4),
            nn.ReLU(),
            nn.Linear(n_embed*4,n_embed),
            nn.Dropout(dropout),
        )
    def forward(self,x):
        return self.net(x)


class Block(nn.Module):

    def __init__(self, n_embed, n_head):
        super().__init__()
        head_size = n_embed // n_head
        self.sa = MultiHeadAttention(n_head,head_size)
        self.ffwd = FeedForward(n_embed)
        self.ln1 = nn.LayerNorm(n_embed)
        self.ln2 = nn.LayerNorm(n_embed)

    def forward(self, x):
        x = x+ self.sa(self.ln1(x))
        x = x+ self.ffwd(self.ln2(x))
        return x

class BigramLanguageModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_embadding_table = nn.Embedding(vocab_size, n_embed) # vocab_size = the unique characters in the text
        self.position_embadding_table = nn.Embedding(block_size, n_embed)
        self.blocks = nn.Sequential(*[Block(n_embed,n_head) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embed)
        self.lm_head = nn.Linear(n_embed,vocab_size)
                # better init, not covered in the original GPT video, but important, will cover in followup video
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
    


    def forward(self, idx, targets=None):
        B,T = idx.shape
        tok_emb = self.token_embadding_table(idx)
        pos_emb = self.position_embadding_table(torch.arange(T,device=device)) # makes a tensor of dimension 1 upto- 0 to T-1.
        x = pos_emb + tok_emb
        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)

        if targets == None:
            loss = None
        else:
            B,T,C = logits.shape
            logits = logits.view(B*T,C)
            targets = targets.view(-1) # could also write as targets.view(B*T)
            loss = F.cross_entropy(logits, targets)

        return logits, loss
    
    def generate(self,idx, max_new_token):
        # idx is the (B,T) array of indices in the current context . b= batch size t = block_size
        for _ in range(max_new_token):
            #crop idx to the last block_size token
            idx_cond = idx[:,-block_size:]
            #get the predictions
            logits, loss = self(idx_cond)
            #focus on the last time step 
            logits = logits[:,-1,:] #become(B,C) to get the last vector-as our prediction depends on the last one only
            #apply softmax to get probabilities
            probs = F.softmax(logits,dim=1)
            # sample from the distribution
            idx_next = torch.multinomial(probs, num_samples=1)
            #append the sampled index to the running sequence
            idx = torch.cat((idx,idx_next), dim=1)
        return idx

model = BigramLanguageModel()
m = model.to(device)

optimizer = torch.optim.AdamW(m.parameters(), lr=3e-4)

for iter in range(max_iters):
    if iter%eval_interval==0:
        losses = estimate_loss()
        print(f"step {iter}: train loss= {losses['train']:.4f} val loss= {losses['val']:.4f}"
              
              )

    xb, yb = get_batch('train')

    logits, loss = m(xb,yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()



# 1. Initialize the context on the correct device
# The input for generation starts with a single token (index 0)
context = torch.zeros((1, 1), dtype=torch.long, device=device)

# 2. Generate the tokens
# We set max_new_token to 10000
generated_indices = m.generate(idx=context, max_new_token=10000)[0].tolist()

# 3. Decode the indices into a text string
generated_text = decode(generated_indices)

# 4. Save the generated text to a file
output_file_name = 'generated_output.txt'
with open(output_file_name, 'w', encoding='utf-8') as f:
    f.write(generated_text)

print("-" * 50)
print(f"✅ Generation complete. 10000 tokens saved to {output_file_name}")
print("-" * 50)

# Optional: Print the start of the generated text to the console
print("First 500 characters of generated text:\n")
print(generated_text[:500])