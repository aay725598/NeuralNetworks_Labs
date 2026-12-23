import torch
import torch.nn as nn


class CCCLoss(nn.Module):
    """1 - concordance correlation coefficient, averaged over targets.

    This is the objective used in Tzirakis et al. (arXiv:1704.08619).
    """

    def __init__(self, eps=1e-8):
        super().__init__()
        self.eps = eps

    def forward(self, logits, targets):
        logits = logits.float()
        targets = targets.float()
        mean_pred = logits.mean(dim=0)
        mean_true = targets.mean(dim=0)
        var_pred = logits.var(dim=0, unbiased=False)
        var_true = targets.var(dim=0, unbiased=False)
        cov = ((logits - mean_pred) * (targets - mean_true)).mean(dim=0)
        ccc = 2.0 * cov / (
            var_pred + var_true + (mean_pred - mean_true) ** 2 + self.eps
        )
        return (1.0 - ccc).mean()


class TotalLoss(nn.Module):
    def __init__(self, loss_param, num_samples_per_classes, cuda_id):
        super().__init__()
        self.loss_param = loss_param
        self.loss_types = list(loss_param.keys())
        self.ccc_loss = CCCLoss()

    def forward(
        self, logits, targets, emb=None, emb_norm=None, step=None, summary_writer=None
    ):
        total_loss = 0

        if "MSE" in self.loss_types:
            total_loss += self.loss_param["MSE"]["w"] * nn.MSELoss()(logits, targets)

        if "CCC" in self.loss_types:
            total_loss += self.loss_param["CCC"]["w"] * self.ccc_loss(logits, targets)

        return total_loss
