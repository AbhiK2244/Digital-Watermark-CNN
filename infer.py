# infer.py
import argparse
from PIL import Image
from algorithms.watermark_cnn import WatermarkCNN
from algorithms.utils import save_tensor_image
from algorithms.dataset import WatermarkDataset
from algorithms.dataset import WatermarkDataset
from algorithms.dataset import WatermarkDataset
import torchvision.transforms as T
import torch

transform_rgb = T.Compose([T.Resize((256,256)), T.ToTensor()])

# def load_img(path, grayscale=False):
#     im = Image.open(path).convert('L' if grayscale else 'RGB')
#     return transform_rgb(im).unsqueeze(0) if not grayscale else T.ToTensor()(im).unsqueeze(0)
transform_rgb = T.Compose([
    T.Resize((256, 256)),
    T.ToTensor()
])

transform_gray = T.Compose([
    T.Resize((256, 256)),
    T.Grayscale(),
    T.ToTensor()
])

def load_img(path, grayscale=False):
    im = Image.open(path)

    if grayscale:
        im = transform_gray(im)
    else:
        im = transform_rgb(im)

    return im.unsqueeze(0)

def main(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = WatermarkCNN(device=device)
    model.load(args.ckpt, map_location=device)

    cover = load_img(args.cover, grayscale=False)  # [1,3,H,W]
    watermark = load_img(args.watermark, grayscale=True)  # [1,1,H,W]

    watermarked = model.embed(cover, watermark)
    save_tensor_image(watermarked, args.out_watermarked)
    print("Saved watermarked image to", args.out_watermarked)

    # optionally simulate attack before extraction by user
    wm_for_extract = watermarked
    if args.attack == "jpeg":
        from algorithms.attacks import jpeg_compress
        wm_for_extract = jpeg_compress(wm_for_extract[0]).unsqueeze(0)

    extracted = model.extract(wm_for_extract)
    save_tensor_image(extracted, args.out_extracted)
    print("Saved extracted watermark to", args.out_extracted)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--cover", type=str, required=True)
    parser.add_argument("--watermark", type=str, required=True)
    parser.add_argument("--out_watermarked", type=str, default="watermarked.png")
    parser.add_argument("--out_extracted", type=str, default="extracted.png")
    parser.add_argument("--attack", type=str, default=None, choices=[None, "jpeg"])
    args = parser.parse_args()
    main(args)  