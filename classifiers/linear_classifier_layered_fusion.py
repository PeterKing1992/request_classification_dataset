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
        self.layer_weights = nn.Parameter(torch.zeros(self.distilbert.config.n_layers))

    def forward(self, input_ids, attention_mask=None):
        if attention_mask is None:
            attention_mask = input_ids != self.distilbert.config.pad_token_id

        encoded = self.distilbert(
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

