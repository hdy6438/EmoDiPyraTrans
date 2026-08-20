import torch
import torch.nn as nn
from einops import rearrange

from model.AGCRN import AGCRN
from model.DiffCrossTransformer import MultiHeadDifferentialCrossAttention
from model.DiffTransformer import DiffTransformer, MultiHeadDifferentialAttention
from model.RMSNorm import RMSNorm

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'


class GraphEncoder(nn.Module):
    def __init__(self, num_layers, num_node, in_features, out_features, K,
                 num_head=8, num_seeds=1, dropout=0.25):
        super(GraphEncoder, self).__init__()
        self.K = K  # useful for ChebyNet
        self.num_seeds = num_seeds

        self.self_attention = MultiHeadDifferentialAttention(d_model=out_features, num_heads=num_head, lambda_init=0.2,
                                                             dropout=dropout)
        self.cross_attention = MultiHeadDifferentialCrossAttention(d_model=out_features, num_heads=num_head,
                                                                   lambda_init=0.2, dropout=dropout, temperature=0.5)

        self.liner = nn.Linear(num_node * out_features, out_features, bias=False)

        self.seeds = nn.Parameter(torch.randn(1, num_seeds, out_features))
        nn.init.xavier_uniform_(self.seeds)

        self.norm1 = RMSNorm(out_features)
        self.norm2 = RMSNorm(out_features)

        self.encoder = AGCRN(num_nodes=num_node, input_dim=in_features, hidden_dim=out_features, cheb_k=self.K,
                             embed_dim=10, num_layers=num_layers, dropout=dropout)

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # x: b, channel, feature
        x = self.encoder(x)

        x = rearrange(x, 'b s c f  -> (b s) c f')

        x = self.self_attention(self.norm1(x)) + x

        seeds = self.seeds.expand(x.size(0), -1, -1)
        seeds = self.cross_attention(self.norm2(seeds), x, None) + seeds

        liner_x = self.dropout(self.liner(x.view(x.size(0), -1)))

        if self.num_seeds == 1:
            return seeds.squeeze(1) + liner_x
        else:
            # 可以选择 mean 或 max
            return seeds.mean(dim=1) + liner_x
            # 或者: return seeds.max(dim=1)[0]


class EmoDiPyraTrans(nn.Module):
    def __init__(self, layers_graph=[1, 2, 2], layers_transformer=1, num_chan=62,
                 num_feature=5, hidden_graph=16, K=2, num_head=8, dropout=0.25):
        super(EmoDiPyraTrans, self).__init__()
        self.GE1 = GraphEncoder(
            num_layers=layers_graph[0], num_node=num_chan, in_features=num_feature,
            out_features=hidden_graph, K=K, num_head=num_head, dropout=dropout
        )

        self.GE2 = GraphEncoder(
            num_layers=layers_graph[1], num_node=num_chan, in_features=num_feature,
            out_features=hidden_graph, K=K, num_head=num_head, dropout=dropout
        )

        self.transformer = DiffTransformer(num_layers=layers_transformer, num_heads=num_head, d_model=hidden_graph,
                                           dropout=dropout)

        self.to_GNN_out = nn.Linear(num_chan * num_feature, hidden_graph, bias=False)

    def forward(self, x):
        # x: batch, sequence, chan, feature
        b, s, chan, f = x.size()

        # multi-view pyramid residual GNN block
        x_ = self.to_GNN_out(rearrange(x, 'b s c f  -> (b s) c f').view(b * s, -1))
        x1 = self.GE1(x)
        x2 = self.GE2(x)

        x = torch.stack((x_, x1, x2), dim=1)  # b*s, 3, hidden
        x = x.mean(dim=-2)
        x = rearrange(x, '(b s) h -> b s h', b=b, s=s)

        x = self.transformer(x)

        x = torch.mean(x, dim=-2)

        return x


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    data = torch.ones((64, 36, 62, 7)).cuda()
    model = EmoDiPyraTrans(layers_graph=[1, 2], layers_transformer=4,
              num_chan=62, num_feature=7, hidden_graph=32,
              K=4, num_head=16, dropout=0.25).cuda()

    out = model(data)

    print('Done')
