"""Binarized pattern autoencoder with a mixture-density head."""
import torch
import torch.nn as nn
from torch.autograd import Function


class _BinaryLinear(Function):
    """Forward with binary weights, backward through the continuous ones (straight-through)."""

    @staticmethod
    def forward(ctx, x, weight, weight_bin):
        ctx.save_for_backward(x, weight)
        return x.matmul(weight_bin.t())

    @staticmethod
    def backward(ctx, grad_out):
        x, weight = ctx.saved_tensors
        return grad_out.matmul(weight), grad_out.t().matmul(x), None


class _BinaryStep(Function):
    """Step activation; inactive units do not receive negative bias gradient."""

    @staticmethod
    def forward(ctx, x, bias, bias_int):
        ctx.save_for_backward(x, bias, bias_int)
        return (x + bias_int).clamp(0, 1).round()

    @staticmethod
    def backward(ctx, grad_out):
        x, bias, bias_int = ctx.saved_tensors
        on = (x + bias_int).clamp(0, 1).round()
        grad_x = on * grad_out if bias[0] < 0 else grad_out
        grad_bias = (1 - on) * grad_out.clamp(max=0).sum(0) + on * grad_out.sum(0)
        return grad_x, grad_bias, None


class BinaryActivation(nn.Module):
    def __init__(self, size, is_decoder):
        super().__init__()
        self.is_decoder = is_decoder
        self.bias = nn.Parameter(-torch.ones(size))

    def forward(self, x):
        with torch.no_grad():
            b = self.bias.clamp(min=0, max=0) if self.is_decoder else self.bias.clamp(max=-1)
            bias_int = b.int().float()
        return _BinaryStep.apply(x, self.bias, bias_int)

    def clip(self):
        with torch.no_grad():
            if self.is_decoder:
                self.bias.clamp_(min=0, max=0)
            else:
                self.bias.clamp_(max=-1)


class BinarizedLinear(nn.Module):
    """Encoder layer. Weights live in [1/d, 1] and are binarized by sampling during training."""

    def __init__(self, n_in, n_out):
        super().__init__()
        self.n_in = n_in
        self.weight = nn.Parameter(torch.empty(n_out, n_in))
        self.register_buffer("weight_bin", torch.zeros(n_out, n_in))

    def forward(self, x):
        with torch.no_grad():
            self.weight_bin.copy_(self.weight.bernoulli())
        return _BinaryLinear.apply(x, self.weight, self.weight_bin)

    def clip(self):
        with torch.no_grad():
            self.weight.clamp_(1.0 / self.n_in, 1.0)


class TiedDecoder(nn.Module):
    """Decoder sharing the encoder's weights (transposed), including their binarization."""

    def __init__(self, encoder):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(encoder.n_in, encoder.weight.shape[0]))
        self.weight.data = encoder.weight.data.t()
        self.encoder = [encoder]

    def forward(self, z):
        return _BinaryLinear.apply(z, self.weight, self.encoder[0].weight_bin.t())


class MDNHead(nn.Module):
    """Gaussian mixture over the target. Means and log-variances depend on z; mixing weights are global."""

    def __init__(self, hidden_dim, n_components):
        super().__init__()
        self.mu = nn.Linear(hidden_dim, n_components)
        self.log_var = nn.Linear(hidden_dim, n_components)
        self.pi_logits = nn.Parameter(torch.zeros(1, n_components))
        nn.init.xavier_normal_(self.mu.weight)
        nn.init.xavier_normal_(self.log_var.weight)
        nn.init.constant_(self.log_var.bias, 0.0)

    def forward(self, z):
        return self.mu(z), self.log_var(z).clamp(-10, 5), self.pi_logits.expand(z.shape[0], -1)

    def pi(self):
        return torch.softmax(self.pi_logits, dim=1).squeeze(0)


class RegresNapsNet(nn.Module):
    def __init__(self, n_features, hidden_dim, n_components):
        super().__init__()
        self.encoder = BinarizedLinear(n_features, hidden_dim)
        nn.init.xavier_normal_(self.encoder.weight)
        self.decoder = TiedDecoder(self.encoder)
        self.act_hidden = BinaryActivation(hidden_dim, is_decoder=False)
        self.act_out = BinaryActivation(n_features, is_decoder=True)
        self.head = MDNHead(hidden_dim, n_components)

    def forward(self, x):
        z = self.act_hidden(self.encoder(x))
        x_hat = self.act_out(self.decoder(z))
        mu, log_var, pi_logits = self.head(z)
        return x_hat, mu, log_var, pi_logits, z

    def _apply(self, fn, *args, **kwargs):
        super()._apply(fn, *args, **kwargs)
        self.decoder.weight.data = self.encoder.weight.data.t()
        return self

    def clip(self):
        self.encoder.clip()
        self.act_hidden.clip()
        self.act_out.clip()
