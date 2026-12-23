import torch
from torch import nn


class TSNE(nn.Module):
    def __init__(self, n_points, n_dim):
        self.n_points = n_points
        self.n_dim = n_dim
        super().__init__()
        # Logit of datapoint-to-topic weight
        self.logits = nn.Embedding(n_points, n_dim)

    def forward(self, pij, i, j):
        # pij - значения сходства между точками данных
        # i, j - индексы точек
        # Coordinates of points in the low-dimensional space
        y = self.logits.weight
        yi = y[i]
        yj = y[j]

        # Student-t kernel: q_ij ~ (1 + ||y_i - y_j||^2)^(-1)
        dist2 = ((yi - yj) ** 2).sum(dim=1)
        num = 1.0 / (1.0 + dist2)

        # Normalize over all pairs to get a probability distribution Q
        qij = num / num.sum()

        # P from sklearn is already normalized, but normalize defensively
        pij = pij / pij.sum()

        # Kullback-Leibler divergence KL(P || Q)
        eps = 1e-12
        loss_kld = pij * (torch.log(pij + eps) - torch.log(qij + eps))
        return loss_kld.sum()

    def __call__(self, *args):
        return self.forward(*args)
