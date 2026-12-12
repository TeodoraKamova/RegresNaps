"""Training loss: reconstruction, prediction of y, sparsity and binarization."""
import torch
import torch.nn.functional as F


def reconstruction(x_hat, x, density):
    """Sparsity-aware reconstruction: false positives weighted by the data density, false negatives by its complement."""
    false_pos = F.relu(x_hat - x).sum(1).mul(density).mean()
    false_neg = F.relu(x - x_hat).sum(1).mul(1 - density).mean()
    return false_pos + false_neg


def sparsity(weight, strength):
    """r_s: penalizes each unit's total encoder weight above the uniform level."""
    n = weight.shape[1]
    return torch.mean(strength * (weight - 1.0 / n).sum(1).clamp(min=1).pow(2))


def binarization(weight, k, lam):
    """r_b: elastic penalty pulling every encoder weight toward 0 or 1."""
    w = weight - 1.0 / weight.shape[1]
    elastic = lambda v: k * v.abs() + lam * v.pow(2)
    return torch.mean(torch.minimum(elastic(w), elastic(w - 1)))


def prediction(mu, log_var, pi_logits, y, mean_error_weight):
    """Negative log-likelihood of y under the mixture, plus the absolute error of the mixture mean."""
    y = y.view(-1, 1)
    std = torch.exp(0.5 * log_var)
    log_prob = torch.distributions.Normal(mu, std).log_prob(y.expand_as(mu))
    nll = -torch.logsumexp(F.log_softmax(pi_logits, dim=1) + log_prob, dim=1)
    mean = (F.softmax(pi_logits, dim=1) * mu).sum(1, keepdim=True)
    return nll.mean() + mean_error_weight * F.l1_loss(mean, y)
