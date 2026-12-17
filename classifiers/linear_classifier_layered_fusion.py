import torch
import torch.nn as nn

from classifiers.linear_classifier import ticketClassifier as Classifier384


class ticketClassifier(Classifier384):
    def __init__(self, backbone="distilbert"):
        super().__init__(backbone)
        self.layer_weights = nn.Parameter(torch.zeros(self.backbone.config.num_hidden_layers))

    def forward(self, input_ids, attention_mask=None):
        if attention_mask is None:
            attention_mask = input_ids != self.backbone.config.pad_token_id

        encoded = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True
        )
        hidden_states = torch.stack([h[:, 0, :] for h in encoded.hidden_states[1:]])
        layer_weights = torch.softmax(self.layer_weights, dim=0)
        fused = torch.zeros_like(hidden_states[0])
        for i in range(len(layer_weights)):
            fused += layer_weights[i] * hidden_states[i]

        x = self.relu(self.layer1(fused))
        return self.output(x), x

