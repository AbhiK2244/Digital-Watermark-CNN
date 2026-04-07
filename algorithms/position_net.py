# algorithms/position_net.py
import torch
import torch.nn as nn
import torch.nn.functional as F

class PositionNet(nn.Module):
    def __init__(self):
        super(PositionNet, self).__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4,4))
        )

        self.fc = nn.Sequential(
            nn.Linear(128*4*4, 128),
            nn.ReLU(),
            nn.Linear(128, 4)  # tx, ty, scale_x, scale_y
        )

    def forward(self, cover):
        x = self.features(cover)
        x = x.view(x.size(0), -1)

        params = self.fc(x)

        # constrain outputs
        tx = torch.tanh(params[:,0]) * 0.5   # translation x
        ty = torch.tanh(params[:,1]) * 0.5   # translation y
        sx = torch.sigmoid(params[:,2]) * 0.5 + 0.2  # scale range (0.2–0.7)
        sy = torch.sigmoid(params[:,3]) * 0.5 + 0.2

        theta = torch.zeros(cover.size(0), 2, 3).to(cover.device)

        theta[:,0,0] = sx
        theta[:,1,1] = sy
        theta[:,0,2] = tx
        theta[:,1,2] = ty

        return theta









# import torch
# import torch.nn as nn
# import torch.nn.functional as F

# class PositionNet(nn.Module):
#     def __init__(self):
#         super(PositionNet, self).__init__()
#         self.features = nn.Sequential(
#             nn.Conv2d(3, 32, kernel_size=3, padding=1),
#             nn.ReLU(inplace=True),
#             nn.MaxPool2d(2),

#             nn.Conv2d(32, 64, kernel_size=3, padding=1),
#             nn.ReLU(inplace=True),
#             nn.MaxPool2d(2),

#             nn.Conv2d(64, 128, kernel_size=3, padding=1),
#             nn.ReLU(inplace=True),
#             nn.MaxPool2d(2)
#         )

#         self.fc = nn.Sequential(
#             nn.Linear(128 * 32 * 32, 256),
#             nn.ReLU(inplace=True),
#             nn.Linear(256, 6)
#         )

#     def forward(self, cover):
#         x = self.features(cover)
#         x = x.view(x.size(0), -1)
#         theta = self.fc(x).view(-1, 2, 3)

#         # keep scale and translation in a usable range
#         # optional but helpful
#         return theta