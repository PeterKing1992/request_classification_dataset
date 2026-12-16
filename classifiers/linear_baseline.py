import torch.nn as nn

from get_pretrained import get_pretrained_model


class ticketClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.distilbert = get_pretrained_model()
        self.output = nn.Linear(768, 77)

    def forward(self, input_ids, attention_mask=None):
        if attention_mask is None:
            attention_mask = input_ids != self.distilbert.config.pad_token_id

        encoded = self.distilbert(input_ids=input_ids, attention_mask=attention_mask)
        x = encoded.last_hidden_state[:, 0, :]
        return self.output(x), x
