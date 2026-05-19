import torch
import torch.distributed as dist


class GatherLayer(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input):
        ctx.save_for_backward(input)
        output = [torch.zeros_like(input) for _ in
                  range(dist.get_world_size())]
        dist.all_gather(output, input)
        return tuple(output)

    @staticmethod
    def backward(ctx, *grads):
        (input,) = ctx.saved_tensors
        grad_out = torch.zeros_like(input)
        grad_out[:] = grads[dist.get_rank()]
        return grad_out


class NT_Xent(torch.nn.Module):
    def __init__(self, batch_size, temperature, world_size):
        super().__init__()
        self.batch_size = batch_size
        self.temperature = temperature
        self.world_size = world_size
        self.n = self.batch_size * self.world_size

        self.mask = self.mask_correlated_samples()
        self.criterion = torch.nn.CrossEntropyLoss(reduction="sum")
        self.similarity_f = torch.nn.CosineSimilarity(dim=2)

    def mask_correlated_samples(self):
        mask = torch.ones((2 * self.n, 2 * self.n), dtype=bool)
        mask = mask.fill_diagonal_(0)
        for i in range(self.n):
            mask[i, self.n + i] = 0
            mask[self.n + i, i] = 0
        return mask

    def forward(self, z_i, z_j):
        if self.world_size > 1:
            z_i = torch.cat(GatherLayer.apply(z_i), dim=0)
            z_j = torch.cat(GatherLayer.apply(z_j), dim=0)
        z = torch.cat((z_i, z_j), dim=0)

        sim = self.similarity_f(
            z.unsqueeze(1), z.unsqueeze(0)
            ) / self.temperature

        sim_i_j = torch.diag(sim, self.n)
        sim_j_i = torch.diag(sim, -self.n)

        positive_samples = torch.cat((sim_i_j, sim_j_i),
                                     dim=0).reshape(2 * self.n, 1)
        negative_samples = sim[self.mask].reshape(2 * self.n, -1)

        labels = torch.zeros(2 * self.n).to(positive_samples.device).long()
        logits = torch.cat((positive_samples, negative_samples), dim=1)
        loss = self.criterion(logits, labels)
        loss /= (2 * self.n)
        return loss
