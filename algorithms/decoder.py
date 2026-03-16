# algorithms/decoder.py
import torch
import torch.nn as nn

class DecoderCNN(nn.Module):
    def __init__(self):
        super(DecoderCNN, self).__init__()
        self.decoder = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),

            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),

            nn.Conv2d(64, 1, kernel_size=3, padding=1),
            nn.Sigmoid()  # watermark in [0,1]
        )

    def forward(self, watermarked):
        return self.decoder(watermarked)