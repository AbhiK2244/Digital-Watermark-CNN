# train.py
import argparse
import os
from torch.utils.data import DataLoader
import torch
from algorithms.watermark_cnn import WatermarkCNN
from algorithms.dataset import WatermarkDataset
from algorithms.attacks import random_attack
from algorithms.utils import save_tensor_image
from algorithms.metrics import psnr, ssim_rgb, ncc
import numpy as np

def to_np(t):
    return t.detach().cpu().numpy().transpose(1,2,0)

def evaluate_sample(cover, watermarked, watermark, extracted, out_dir, idx):
    # save images and compute metrics
    save_tensor_image(cover, os.path.join(out_dir, f"cover_{idx}.png"))
    save_tensor_image(watermarked, os.path.join(out_dir, f"watermarked_{idx}.png"))
    save_tensor_image(extracted, os.path.join(out_dir, f"extracted_{idx}.png"))
    save_tensor_image(watermark, os.path.join(out_dir, f"watermark_{idx}.png"))

    # compute psnr/ssim between cover and watermarked
    c = to_np(cover[0])
    w = to_np(watermarked[0])
    ps = psnr(w, c)
    ss = ssim_rgb(w, c)

    # compute ncc between watermark and extracted (single-channel)
    wm = watermark[0].detach().cpu().numpy().transpose(1,2,0)[:,:,0]
    ext = extracted[0].detach().cpu().numpy().transpose(1,2,0)[:,:,0]
    nn = ncc(wm, ext)

    return ps, ss, nn

def main(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)

    ds = WatermarkDataset(args.cover_dir, watermark_dir=args.watermark_dir, image_size=args.image_size)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=2)

    model = WatermarkCNN(device=device, lr=args.lr, alpha=args.alpha, beta=args.beta)
    os.makedirs(args.out_dir, exist_ok=True)

    global_step = 0
    for epoch in range(args.epochs):
        epoch_loss = 0.0
        for i, (cover, watermark) in enumerate(dl):
            # optionally apply watermark augmentation or random transform to watermark here
            # Training step
            loss, cover_l, wm_l = model.train_step(cover, watermark)
            epoch_loss += loss
            global_step += 1

            if global_step % args.log_interval == 0:
                print(f"Epoch {epoch+1}/{args.epochs} Step {global_step} Loss: {loss:.6f} cover_loss:{cover_l:.6f} wm_loss:{wm_l:.6f}")

            # sample evaluation: embed -> attack -> decode
            if global_step % args.sample_interval == 0:
                with torch.no_grad():
                    watermarked = model.embed(cover, watermark)  # [B,3,H,W]
                    # apply simulated attack to watermarked images before decoding
                    attacked = random_attack(watermarked if watermarked.dim()==4 else watermarked[0])
                    # ensure attacked shape [B,3,H,W]
                    if attacked.dim() == 3:
                        attacked = attacked.unsqueeze(0)
                    extracted = model.extract(attacked)
                    ps, ss, nn = evaluate_sample(cover, watermarked, watermark, extracted, args.out_dir, global_step)
                    print(f"Sample metrics PSNR:{ps:.3f} SSIM:{ss:.4f} NCC:{nn:.4f}")

        avg_loss = epoch_loss / len(dl)
        print(f"Epoch {epoch+1} finished. Avg Loss: {avg_loss:.6f}")

        # save checkpoint every epoch
        ckpt_path = os.path.join(args.out_dir, f"ckpt_epoch{epoch+1}.pth")
        model.save(ckpt_path)
        print("Saved checkpoint:", ckpt_path)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cover_dir", type=str, required=True, help="folder with cover images")
    parser.add_argument("--watermark_dir", type=str, default=None, help="folder with watermark images (optional)")
    parser.add_argument("--out_dir", type=str, default="outputs", help="where to write samples and checkpoints")
    parser.add_argument("--image_size", type=int, default=256)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--beta", type=float, default=1.0)
    parser.add_argument("--log_interval", type=int, default=20)
    parser.add_argument("--sample_interval", type=int, default=100)
    args = parser.parse_args()
    main(args)