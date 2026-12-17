import torch.nn as nn

from get_pretrained import get_pretrained_model


class ticketClassifier(nn.Module):
    def __init__(self, pooling="cls"):
        super().__init__()
        if pooling not in ("mean", "cls"):
            raise ValueError("RoBERTa pooling must be 'mean' or 'cls'")
        self.pooling = pooling
        self.roberta = get_pretrained_model("roberta", add_pooling_layer=False)
        self.output = nn.Linear(self.roberta.config.hidden_size, 77)

    def forward(self, input_ids, attention_mask=None):
        if attention_mask is None:
            attention_mask = input_ids != self.roberta.config.pad_token_id

        encoded = self.roberta(input_ids=input_ids, attention_mask=attention_mask)
        tokens = encoded.last_hidden_state
        if self.pooling == "mean":
            mask = attention_mask.unsqueeze(-1).to(tokens.dtype)
            x = (tokens * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
        else:
            x = tokens[:, 0, :]
        return self.output(x), x
