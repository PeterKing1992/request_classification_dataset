import torch.nn as nn

from get_pretrained import get_pretrained_model


class ticketClassifier(nn.Module):
    def __init__(self):
        super().__init__()

        self.distilbert = get_pretrained_model()
        self.layer1 = nn.Linear(768, 384)
        self.layer2 = nn.Linear(384, 384)
        self.relu = nn.ReLU()
        self.output = nn.Linear(384, 77)

    def forward(self, input_ids, attention_mask=None):
        if attention_mask is None:
            attention_mask = input_ids != self.distilbert.config.pad_token_id

        encoded = self.distilbert(input_ids=input_ids, attention_mask=attention_mask)
        x = encoded.last_hidden_state[:, 0, :]
        x = self.relu(self.layer1(x))
        x = self.relu(self.layer2(x))
        return self.output(x), x
