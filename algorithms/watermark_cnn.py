# algorithms/watermark_cnn.py
import torch
from .encoder import EncoderCNN
from .decoder import DecoderCNN
from .losses import WatermarkLoss

class WatermarkCNN:
    def __init__(self, device="cuda" if torch.cuda.is_available() else "cpu", lr=1e-3, alpha=1.0, beta=1.0):
        self.device = device
        self.encoder = EncoderCNN().to(device)
        self.decoder = DecoderCNN().to(device)
        self.criterion = WatermarkLoss(alpha=alpha, beta=beta)
        self.optimizer = torch.optim.Adam(
            list(self.encoder.parameters()) + list(self.decoder.parameters()), lr=lr
        )

    def train_step(self, cover, watermark):
        """
        cover: tensor [B,3,H,W]
        watermark: tensor [B,1,H,W]
        """
        self.encoder.train()
        self.decoder.train()

        cover = cover.to(self.device)
        watermark = watermark.to(self.device)

        watermarked = self.encoder(cover, watermark)
        extracted = self.decoder(watermarked)

        loss, cover_loss, watermark_loss = self.criterion(cover, watermarked, watermark, extracted)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        return loss.item(), cover_loss.item(), watermark_loss.item()

    def embed(self, cover, watermark):
        self.encoder.eval()
        cover = cover.to(self.device)
        watermark = watermark.to(self.device)
        with torch.no_grad():
            return self.encoder(cover, watermark).cpu()

    def extract(self, watermarked):
        self.decoder.eval()
        watermarked = watermarked.to(self.device)
        with torch.no_grad():
            return self.decoder(watermarked).cpu()

    def save(self, path):
        torch.save({
            'encoder': self.encoder.state_dict(),
            'decoder': self.decoder.state_dict(),
        }, path)

    def load(self, path, map_location=None):
        ckpt = torch.load(path, map_location=map_location)
        self.encoder.load_state_dict(ckpt['encoder'])
        self.decoder.load_state_dict(ckpt['decoder'])