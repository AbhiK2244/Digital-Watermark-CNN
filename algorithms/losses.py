# algorithms/losses.py
import torch.nn as nn

class WatermarkLoss(nn.Module):
    def __init__(self, alpha=1.0, beta=7.0):
        super().__init__()

        self.alpha = alpha
        self.beta = beta

        self.mse = nn.MSELoss()
        self.bce = nn.BCELoss()

    def forward(self, cover, watermarked, watermark, extracted):

        # image quality
        cover_loss = self.mse(cover, watermarked)

        # watermark clarity (VERY IMPORTANT)
        watermark_loss = self.bce(extracted, watermark)

        total_loss = self.alpha * cover_loss + self.beta * watermark_loss

        return total_loss, cover_loss, watermark_loss




# # algorithms/losses.py
# import torch.nn as nn

# class WatermarkLoss(nn.Module):
#     def __init__(self, alpha=1.0, beta=1.0):
#         super().__init__()
#         self.alpha = alpha  # weight for cover image loss
#         self.beta = beta    # weight for watermark loss
#         self.mse = nn.MSELoss()

#     def forward(self, cover, watermarked, watermark, extracted):
#         cover_loss = self.mse(cover, watermarked)
#         watermark_loss = self.mse(watermark, extracted)
#         total_loss = self.alpha * cover_loss + self.beta * watermark_loss
#         return total_loss, cover_loss, watermark_loss