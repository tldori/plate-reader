import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from satrn import SATRNSmall

def preprocess(image, config):
    image = image.convert("RGB")
    ratio = image.width / image.height
    bucket = next(b for b in config["preprocessing"]["buckets"] if b["max_ratio"] is None or ratio < b["max_ratio"])
    h, w = bucket["height"], bucket["width"]
    scale = min(w / image.width, h / image.height)
    nw, nh = max(1, round(image.width*scale)), max(1, round(image.height*scale))
    arr = np.asarray(image.resize((nw, nh), Image.Resampling.BILINEAR), dtype=np.float32) / 127.5 - 1
    x, y = (w-nw)//2, (h-nh)//2
    canvas = np.zeros((h,w,3), dtype=np.float32)
    mask = np.zeros((h,w), dtype=bool)
    canvas[y:y+nh, x:x+nw] = arr
    mask[y:y+nh, x:x+nw] = True
    return torch.from_numpy(canvas).permute(2,0,1).unsqueeze(0), torch.from_numpy(mask).unsqueeze(0)

def load_model(folder=None, device="cpu"):
    folder = Path(folder or Path(__file__).parent)
    cfg = json.loads((folder/"config.json").read_text(encoding="utf-8"))
    model = SATRNSmall(len(cfg["tokens"]), pad=cfg["pad"], bos=cfg["bos"], eos=cfg["eos"], **cfg["architecture"])
    model.load_state_dict(torch.load(folder/"model.pt", map_location="cpu", weights_only=True), strict=True)
    return model.to(device).eval(), cfg

@torch.inference_mode()
def recognize(image, model, cfg):
    x, mask = preprocess(image, cfg)
    device = next(model.parameters()).device
    ids, _ = model.generate(x.to(device), mask.to(device))
    out = []
    for i in ids[0].tolist():
        if i == cfg["eos"]:
            break
        if i >= 3:
            out.append(cfg["tokens"][i])
    return "".join(out)

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("image")
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    model, cfg = load_model(device=args.device)
    with Image.open(args.image) as im:
        print(recognize(im, model, cfg))
