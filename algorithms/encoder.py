# algorithms/encoder.py
import torch
import torch.nn as nn

class EncoderCNN(nn.Module):
    def __init__(self):
        super(EncoderCNN, self).__init__()
        # Input channels: cover (3) + watermark (1) = 4
        self.encoder = nn.Sequential(
            nn.Conv2d(4, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),

            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),

            nn.Conv2d(64, 3, kernel_size=3, padding=1),
            nn.Sigmoid()  # outputs in [0,1]
        )

    def forward(self, cover, watermark):
        # cover: [B,3,H,W], watermark: [B,1,H,W]
        x = torch.cat([cover, watermark], dim=1)
        return self.encoder(x)