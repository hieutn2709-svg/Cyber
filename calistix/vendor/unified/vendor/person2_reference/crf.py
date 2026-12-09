"""Linear-chain CRF with support for partially observed labels.

`mask` identifies real sequence positions (including special tokens, excluding padding).
`known_mask` identifies positions whose gold tag is known; positions omitted because a gold
span crosses a training window boundary are marginalized over rather than mislabeled as O.
Transitions are indexed previous_tag -> current_tag.
"""
import torch
from torch import nn


class LinearChainCRF(nn.Module):
    def __init__(self, num_tags: int):
        super().__init__()
        self.num_tags = num_tags
        self.transitions = nn.Parameter(torch.empty(num_tags, num_tags))
        self.start_transitions = nn.Parameter(torch.empty(num_tags))
        self.end_transitions = nn.Parameter(torch.empty(num_tags))
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.uniform_(self.transitions, -0.1, 0.1)
        nn.init.uniform_(self.start_transitions, -0.1, 0.1)
        nn.init.uniform_(self.end_transitions, -0.1, 0.1)

    def forward(self, emissions, tags, mask, known_mask=None):
        """Mean log-likelihood; negative value is minimized by the trainer.

        Args:
            emissions: [B,T,C]
            tags: [B,T], safe tag IDs at known positions (ignored values are clamped to O)
            mask: [B,T] true for real sequence tokens, false for padding
            known_mask: [B,T] true where `tags` is observed. If omitted, all sequence
                positions are treated as observed (legacy API).
        """
        if emissions.ndim != 3 or tags.shape != emissions.shape[:2] or mask.shape != tags.shape:
            raise ValueError("Expected emissions [B,T,C], tags [B,T], mask [B,T].")
        mask = mask.bool()
        if not torch.all(mask[:, 0]):
            raise ValueError("Every CRF sequence must have at least one active token at position 0.")
        tags = tags.long().clamp_min(0)
        if known_mask is None:
            known_mask = mask
        else:
            if known_mask.shape != tags.shape:
                raise ValueError("known_mask must have shape [B,T].")
            known_mask = known_mask.bool() & mask
        constrained = self._log_partition(emissions, mask, tags=tags, known_mask=known_mask)
        normalizer = self._log_partition(emissions, mask)
        return (constrained - normalizer).mean()

    def _log_partition(self, emissions, mask, tags=None, known_mask=None):
        batch, seq_len, _ = emissions.shape
        alpha = self.start_transitions.unsqueeze(0) + emissions[:, 0]
        if tags is not None and known_mask is not None:
            allowed = (~known_mask[:, 0].unsqueeze(1)) | (torch.arange(self.num_tags, device=emissions.device).unsqueeze(0) == tags[:, 0].unsqueeze(1))
            alpha = alpha.masked_fill(~allowed, float("-inf"))
        tag_ids = torch.arange(self.num_tags, device=emissions.device).view(1, -1)
        for t in range(1, seq_len):
            nxt = alpha.unsqueeze(2) + self.transitions.unsqueeze(0) + emissions[:, t].unsqueeze(1)
            nxt = torch.logsumexp(nxt, dim=1)
            if tags is not None and known_mask is not None:
                allowed = (~known_mask[:, t].unsqueeze(1)) | (tag_ids == tags[:, t].unsqueeze(1))
                nxt = nxt.masked_fill(~allowed, float("-inf"))
            alpha = torch.where(mask[:, t].unsqueeze(1), nxt, alpha)
        return torch.logsumexp(alpha + self.end_transitions.unsqueeze(0), dim=1)

    @torch.no_grad()
    def decode(self, emissions, mask):
        mask = mask.bool()
        if not torch.all(mask[:, 0]):
            raise ValueError("Every CRF sequence must have at least one active token at position 0.")
        batch, seq_len, _ = emissions.shape
        score = self.start_transitions.unsqueeze(0) + emissions[:, 0]
        history = []
        for t in range(1, seq_len):
            next_score = score.unsqueeze(2) + self.transitions.unsqueeze(0) + emissions[:, t].unsqueeze(1)
            best_score, best_path = next_score.max(dim=1)
            score = torch.where(mask[:, t].unsqueeze(1), best_score, score)
            history.append(best_path)
        score = score + self.end_transitions.unsqueeze(0)
        _, best_last_tag = score.max(dim=1)
        paths = []
        for b in range(batch):
            length = int(mask[b].long().sum().item())
            tag = int(best_last_tag[b].item())
            path = [tag]
            for hist in reversed(history[:max(0, length-1)]):
                tag = int(hist[b, tag].item())
                path.append(tag)
            paths.append(list(reversed(path)))
        return paths
