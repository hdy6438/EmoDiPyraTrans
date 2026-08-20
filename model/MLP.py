import torch.nn as nn


class MLP(nn.Module):
    def __init__(self, in_feature=32, out_feature=2):
        super(MLP, self).__init__()
        self.MLP = nn.Sequential(
            nn.Linear(in_feature, in_feature // 2),
            nn.ReLU(),
            nn.BatchNorm1d(in_feature // 2),
            nn.Linear(in_feature // 2, out_feature)
        )

    def forward(self, x):
        x = self.MLP(x)
        return x
