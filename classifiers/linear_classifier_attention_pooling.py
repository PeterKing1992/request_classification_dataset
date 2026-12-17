import torch
import torch.nn as nn

from classifiers.linear_classifier import ticketClassifier as Classifier384


class ticketClassifier(Classifier384):
    def __init__(self, backbone="distilbert"):
        super().__init__(backbone)
        self.attention_pooling = nn.Linear(768, 1, bias=False)

    def forward(self, input_ids, attention_mask=None):
        if attention_mask is None:
            attention_mask = input_ids != self.backbone.config.pad_token_id

        encoded = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        x = encoded.last_hidden_state
        attention_weights = self.attention_pooling(x).squeeze(-1)
        attention_weights = attention_weights.masked_fill(attention_mask == 0, float("-inf"))
        weights = torch.softmax(attention_weights, dim=1)
        x = torch.sum(x * weights.unsqueeze(-1), dim=1)

        x = self.relu(self.layer1(x))
        return self.output(x), x

