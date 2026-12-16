import torch
import torch.nn as nn

from get_pretrained import get_pretrained_model


class ticketClassifier(nn.Module):
    def __init__(self):
        super().__init__()

        self.distilbert = get_pretrained_model()
        self.layer1 = nn.Linear(768, 384)
        self.relu = nn.ReLU()
        self.output = nn.Linear(384, 77)

    def forward(self, input_ids, attention_mask=None):
        if attention_mask is None:
            attention_mask = input_ids != self.distilbert.config.pad_token_id

        encoded = self.distilbert(input_ids=input_ids, attention_mask=attention_mask)
        x = encoded.last_hidden_state[:, 0, :]
        x = self.relu(self.layer1(x))
        return self.output(x), x

def supercon_loss(features, labels, temperature=0.1):
    positives = labels[:, None] == labels[None, :]
    positives.fill_diagonal_(False)
    counts = positives.sum(dim=1)
    valid = counts > 0
    if not valid.any():
        return features.sum() * 0

    features = nn.functional.normalize(features, dim=1)
    scores = (features @ features.T) / temperature
    scores.fill_diagonal_(float("-inf"))
    log_probs = torch.log_softmax(scores, dim=1)

    positive_log_probs = torch.where(positives, log_probs, 0.0)
    total_log_probs = positive_log_probs.sum(dim=1)

    valid_totals = total_log_probs[valid]
    valid_counts = counts[valid]
    loss_per_ticket = -valid_totals / valid_counts

    return loss_per_ticket.mean()
