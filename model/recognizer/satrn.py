"""SATRN-Small adaptation of MMOCR (Apache-2.0).
Architecture reference: third_party/mmocr, commit 966296f26ac34cf0e96d40ab4a0a94c9a697909a.
Uses native PyTorch attention and explicit 2D padding masks.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F

def sinusoid(n,d):
    a=torch.arange(n).float()[:,None]*torch.exp(-math.log(10000)*torch.arange(0,d,2).float()/d)
    p=torch.zeros(n,d); p[:,0::2]=a.sin(); p[:,1::2]=a.cos()
    return p

def conv(a,b,k=3,groups=1):
    return nn.Sequential(nn.Conv2d(a,b,k,padding=k//2,groups=groups,bias=False),nn.BatchNorm2d(b),nn.ReLU())

class EncoderBlock(nn.Module):
    def __init__(self,d,heads,inner,dropout):
        super().__init__()
        self.n1=nn.LayerNorm(d); self.n2=nn.LayerNorm(d)
        self.attn=nn.MultiheadAttention(d,heads,dropout=dropout,batch_first=True)
        self.ff=nn.Sequential(conv(d,inner,1),conv(inner,inner,3,inner),conv(inner,d,1))
    def forward(self,x,mask,h,w):
        a=self.n1(x)
        x=x+self.attn(a,a,a,key_padding_mask=mask,need_weights=False)[0]
        a=self.n2(x).masked_fill(mask[...,None],0)
        a=self.ff(a.transpose(1,2).reshape(x.shape[0],x.shape[2],h,w)).flatten(2).transpose(1,2)
        return (x+a).masked_fill(mask[...,None],0)

class SATRNSmall(nn.Module):
    def __init__(self,vocab_size,pad=0,bos=1,eos=2,d=256,heads=8,encoder_layers=6,decoder_layers=6,inner=1024,dropout=.1,max_len=24):
        super().__init__()
        self.pad,self.bos,self.eos,self.max_len=pad,bos,eos,max_len
        self.cnn=nn.Sequential(conv(3,d//2),nn.MaxPool2d(2),conv(d//2,d),nn.MaxPool2d(2))
        self.hs=nn.Sequential(nn.Conv2d(d,d,1),nn.ReLU(),nn.Conv2d(d,d,1),nn.Sigmoid())
        self.ws=nn.Sequential(nn.Conv2d(d,d,1),nn.ReLU(),nn.Conv2d(d,d,1),nn.Sigmoid())
        self.register_buffer('pos2d',sinusoid(100,d))
        self.register_buffer('pos1d',sinusoid(max_len+1,d))
        self.drop=nn.Dropout(dropout)
        self.enc=nn.ModuleList([EncoderBlock(d,heads,inner,dropout) for _ in range(encoder_layers)])
        self.norm=nn.LayerNorm(d)
        self.emb=nn.Embedding(vocab_size,d,padding_idx=pad)
        self.dec=nn.ModuleList([nn.TransformerDecoderLayer(d,heads,inner,dropout,activation='gelu',batch_first=True,norm_first=True) for _ in range(decoder_layers)])
        self.out=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,vocab_size))
    def encode(self,images,valid):
        f=self.cnn(images); b,c,h,w=f.shape
        keep=F.max_pool2d(valid[:,None].float(),4,4).bool()
        mask=~keep.flatten(1)
        avg=(f*keep).sum((2,3),keepdim=True)/keep.sum((2,3),keepdim=True).clamp_min(1)
        f=f+self.hs(avg)*self.pos2d[:h].T[None,:,:,None]+self.ws(avg)*self.pos2d[:w].T[None,:,None,:]
        x=self.drop(f.flatten(2).transpose(1,2)).masked_fill(mask[...,None],0)
        for layer in self.enc: x=layer(x,mask,h,w)
        return self.norm(x),mask
    def decode(self,memory,mask,prefix):
        t=prefix.size(1)
        x=self.drop(self.emb(prefix)+self.pos1d[:t])
        causal=torch.ones(t,t,device=x.device,dtype=torch.bool).triu(1)
        for layer in self.dec:
            x=layer(x,memory,tgt_mask=causal,tgt_key_padding_mask=prefix.eq(self.pad),memory_key_padding_mask=mask)
        return self.out(x)
    def forward(self,images,valid,prefix):
        return self.decode(*self.encode(images,valid),prefix)
    @torch.no_grad()
    def generate(self,images,valid,sample=False):
        return self.generate_encoded(*self.encode(images,valid),sample=sample)
    @torch.no_grad()
    def generate_encoded(self,memory,mask,sample=False):
        prefix=torch.full((len(memory),1),self.bos,device=memory.device,dtype=torch.long)
        done=torch.zeros(len(memory),device=memory.device,dtype=torch.bool)
        logits=[]
        for _ in range(self.max_len):
            z=self.decode(memory,mask,prefix)[:,-1]
            z=z.clone(); z[:,[self.pad,self.bos]]=float('-inf')
            a=torch.distributions.Categorical(logits=z).sample() if sample else z.argmax(-1)
            a=torch.where(done,self.pad,a)
            logits.append(z); prefix=torch.cat([prefix,a[:,None]],1)
            done=done|a.eq(self.eos)
            if done.all(): break
        return prefix[:,1:],torch.stack(logits,1)
