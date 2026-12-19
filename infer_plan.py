"""Single-image CubiCasa5K inference without training dependencies or CUDA extensions."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision.transforms.functional import pil_to_tensor

from datasets import get_dataset_class_labels
from datasets.discrete_tokenizer import DiscreteTokenizer, TokenType
from models import build_model


def load_model(checkpoint, device):
    # The released checkpoint stores its model configuration as an argparse namespace.
    with torch.serialization.safe_globals([argparse.Namespace]):
        state = torch.load(checkpoint, weights_only=True, map_location="cpu", mmap=True)
    args = state["args"]
    if args.dataset_name != "cubicasa" or not args.poly2seq or args.add_cls_token:
        raise ValueError("Expected the CubiCasa5K Raster2Seq checkpoint")
    args.device = str(device)
    tokenizer = DiscreteTokenizer(args.num_bins, args.seq_len)
    model = build_model(args, train=False, tokenizer=tokenizer)
    # The decoder creates fresh attention caches for each input.
    weights = {k: v for k, v in state["ema"].items() if not k.endswith((".k_cache", ".v_cache"))}
    model.load_state_dict(weights)
    return model.eval().to(device), args.image_size


def prepare(image, size):
    scale = size / max(image.size)
    w, h = (max(1, int(n * scale)) for n in image.size)
    offset = ((size - w) // 2, (size - h) // 2)
    canvas = Image.new("RGB", (size, size), "white")
    if image.has_transparency_data:
        rgba = image.convert("RGBA")
        image = Image.new("RGB", image.size, "white")
        image.paste(rgba, mask=rgba.getchannel("A"))
    canvas.paste(image.convert("RGB").resize((w, h), Image.Resampling.BICUBIC), offset)
    return pil_to_tensor(canvas) * (1 / 255), offset, (w / image.width, h / image.height)


def decode(output, size, offset, scale, image_size):
    """Follow engine.py's token voting and area filter, then undo padding and scaling."""
    ids, names = get_dataset_class_labels("cubicasa")
    openings = [ids["Door"], ids["Window"]]
    logits = output["pred_room_logits"][0, :, :-1].cpu().numpy()
    tokens = output["gen_out"][0]
    shapes = []
    start = 0
    for i, token in enumerate([*tokens, TokenType.eos.value]):
        if not isinstance(token, int):
            continue
        if i - start >= 2:
            points = np.rint(np.asarray(tokens[start:i]) * (size - 1))
            scores = logits[start:i]
            label = np.bincount(scores.argmax(axis=1)).argmax()
            if len(points) == 2 and label not in openings:
                label = openings[scores[:, openings].sum(axis=0).argmax()]
            # Drop any part of the prediction in the white padding.
            points = np.clip(points - offset, 0, (np.array(image_size) - 1) * scale)
            x, y = points.T
            area = abs(x @ np.roll(y, 1) - y @ np.roll(x, 1)) / 2
            if (len(points) == 2 and np.any(points[0] != points[1])) or area >= 100:
                xy = (points / scale).round(2).tolist()
                shapes.append({"label": names[label], "points": xy})
        if token == TokenType.eos.value:
            break
        start = i + 1
    return shapes


@torch.inference_mode()
def predict(model, size, image):
    tensor, offset, scale = prepare(image, size)
    device = next(model.parameters()).device
    output = model.forward_inference([tensor.to(device)], use_cache=True)
    shapes = decode(output, size, offset, scale, image.size)
    return {"width": image.width, "height": image.height, "shapes": shapes}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    args = parser.parse_args()
    if args.device == "mps" and not torch.backends.mps.is_available():
        parser.error("MPS is unavailable in this PyTorch installation")
    model, size = load_model(args.checkpoint, args.device)
    with Image.open(args.image) as image:
        print(json.dumps(predict(model, size, image), allow_nan=False))


if __name__ == "__main__":
    main()
