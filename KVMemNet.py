import torch
import torch.nn as nn
import torch.nn.functional as F

class KVMemNet(nn.Module):
  def __init__(self, vocab_size, embed_dim):
    super(KVMemNet, self).__init__()
    self.vocab_size = vocab_size
    self.embed_dim = embed_dim
    # Primary embedding layer
    self.A = nn.Linear(vocab_size, embed_dim)
    # Secondary embedding layer, not used in forward pass
    self.B = nn.Linear(vocab_size, embed_dim)
    

  def forward(self, x, keys, values):
    output = None
    # Start by embedding the inputs for A
    q = self.A(x)
    k = self.A(keys)
    v = self.A(values)

    # Calculate attnetion scores and softmax (Part D Edit -> Changed from handling batching to a
    # more simplified non batching solution
    attn_scores = torch.bmm(q.unsqueeze(1), k.transpose(1,2))
    p = F.softmax(attn_scores.squeeze(1), dim=-1)

    # Get weighted value from unsqueeze
    output = torch.bmm(p.unsqueeze(1), v).squeeze(1)
    return output