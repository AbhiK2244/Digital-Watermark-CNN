# algorithms/encoder.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from .position_net import PositionNet
import random

class EncoderCNN(nn.Module):
    def __init__(self):
        super(EncoderCNN, self).__init__()

        self.position_net = PositionNet()

        self.embed_net = nn.Sequential(
            nn.Conv2d(6, 64, 3, padding=1),
            nn.ReLU(),

            nn.Conv2d(64, 64, 3, padding=1),
            nn.ReLU(),

            nn.Conv2d(64, 3, 3, padding=1),
            nn.Sigmoid()
        )

    def forward(self, cover, watermark):
        B, C, H, W = cover.shape

        theta = self.position_net(cover)

        # resize watermark (bigger = better extraction)
        wm_size = random.randint(32, 64)
        wm_patch = F.interpolate(watermark, size=(wm_size, wm_size), mode='bilinear', align_corners=False)

        # transform watermark into image space
        grid = F.affine_grid(theta, size=(B,1,H,W), align_corners=False)
        wm_transformed = F.grid_sample(wm_patch, grid, align_corners=False)

        # create soft mask
        mask = (wm_transformed > 0.1).float()

        # convert to RGB
        wm_rgb = wm_transformed.repeat(1,3,1,1)

        # blend instead of overwrite
        # blended = cover * (1 - mask) + wm_rgb * mask
        alpha = 0.15   # 🔥 control visibility (0.1–0.3)

        blended = cover + alpha * wm_rgb * mask
        blended = blended.clamp(0,1)

        x = torch.cat([blended, cover], dim=1)

        return self.embed_net(x)







# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# from .position_net import PositionNet

# class EncoderCNN(nn.Module):
#     def __init__(self):
#         super(EncoderCNN, self).__init__()
#         self.position_net = PositionNet()

#         self.embed_net = nn.Sequential(
#             nn.Conv2d(6, 64, kernel_size=3, padding=1),
#             nn.ReLU(inplace=True),

#             nn.Conv2d(64, 64, kernel_size=3, padding=1),
#             nn.ReLU(inplace=True),

#             nn.Conv2d(64, 3, kernel_size=3, padding=1),
#             nn.Sigmoid()
#         )

#     def forward(self, cover, watermark):
#         B, C, H, W = cover.shape

#         # predict location/scale
#         theta = self.position_net(cover)

#         # resize watermark to a small patch first
#         wm_patch = F.interpolate(watermark, size=(64, 64), mode="bilinear", align_corners=False)

#         # warp watermark to the chosen location
#         grid = F.affine_grid(theta, size=(B, 1, H, W), align_corners=False)
#         wm_transformed = F.grid_sample(wm_patch, grid, mode="bilinear", padding_mode="zeros", align_corners=False)

#         # make watermark 3-channel so it can be combined with cover
#         wm_rgb = wm_transformed.repeat(1, 3, 1, 1)

#         # combine cover + watermark region
#         x = torch.cat([cover, wm_rgb], dim=1)

#         # final watermarked image
#         watermarked = self.embed_net(x)
#         return watermarked
















# # # algorithms/encoder.py
# # import torch
# # import torch.nn as nn

# # class EncoderCNN(nn.Module):
# #     def __init__(self):
# #         super(EncoderCNN, self).__init__()
# #         # Input channels: cover (3) + watermark (1) = 4
# #         self.encoder = nn.Sequential(
# #             nn.Conv2d(4, 64, kernel_size=3, padding=1),
# #             nn.ReLU(inplace=True),

# #             nn.Conv2d(64, 64, kernel_size=3, padding=1),
# #             nn.ReLU(inplace=True),

# #             nn.Conv2d(64, 3, kernel_size=3, padding=1),
# #             nn.Sigmoid()  # outputs in [0,1]
# #         )

# #     def forward(self, cover, watermark):
# #         # cover: [B,3,H,W], watermark: [B,1,H,W]
# #         x = torch.cat([cover, watermark], dim=1)
# #         return self.encoder(x)