import torch.nn as nn

from get_pretrained import get_pretrained_model


class ticketClassifier(nn.Module):
    def __init__(self, backbone="distilbert"):
        super().__init__()

        if backbone == "roberta":
            self.roberta = get_pretrained_model("roberta", add_pooling_layer=False)
        else:
            self.distilbert = get_pretrained_model()
        self.layer1 = nn.Linear(768, 384)
        self.relu = nn.ReLU()
        self.output = nn.Linear(384, 77)

    @property
    def backbone(self):
        if hasattr(self, "roberta"):
            return self.roberta
        return self.distilbert

    def forward(self, input_ids, attention_mask=None):
        if attention_mask is None:
            attention_mask = input_ids != self.backbone.config.pad_token_id

        encoded = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        x = encoded.last_hidden_state[:, 0, :]
        x = self.relu(self.layer1(x))
        return self.output(x), x

