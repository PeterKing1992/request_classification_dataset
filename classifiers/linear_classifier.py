import torch.nn as nn


class ticketClassifier(nn.Module):
    def __init__(self):
        super().__init__()

        self.layer1 = nn.Linear(20, 64)
        self.active1 = nn.ReLU()

        self.layer2 = nn.Linear(64, 32)
        self.active2 = nn.ReLU()

        self.output = nn.Linear(32, 1)
        self.sigmoid = nn.Sigmoid()
        
    def forward(self, x):
        x = self.active1(self.layer1(x))
        x = self.active2(self.layer2(x))
        x = self.sigmoid(self.output(x))
        return x
