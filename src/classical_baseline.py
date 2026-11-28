import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from .dataset import Pairs, splits
from .metrics import confusion, summarize

CANDIDATES = {"sobel": ((64,), (128,), (256,)), "canny": ((30, 90), (50, 150), (80, 200))}


def edges(photo, method, params):
    image = np.rint(photo * 255).astype(np.uint8)
    if method == "canny":
        return cv2.Canny(image, *params) > 0
    horizontal = cv2.Sobel(image, cv2.CV_32F, 1, 0)
    vertical = cv2.Sobel(image, cv2.CV_32F, 0, 1)
    return cv2.magnitude(horizontal, vertical) >= params[0]


def evaluate(pairs, light, method, candidates):
    counts = torch.zeros(len(candidates), 3, 1, dtype=torch.int64)
    for index in range(len(pairs)):
        photos, masks = pairs.raw(index)
        target = torch.from_numpy(masks.any(axis=0))[None, None]
        for i, params in enumerate(candidates):
            prediction = torch.from_numpy(edges(photos[light], method, params))[None, None]
            counts[i] += confusion(prediction, target)
    return [summarize(counts[i]) for i in range(len(candidates))]


def main():
    parser = argparse.ArgumentParser(description="Línea base de bordes frente a la unión de defectos")
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--method", choices=CANDIDATES, default="canny")
    parser.add_argument("--light", choices=("diffuse", "raking"), default="raking")
    args = parser.parse_args()
    groups = splits(args.root / "splits.json")
    light = int(args.light == "raking")
    candidates = CANDIDATES[args.method]
    val = evaluate(Pairs(args.root, groups["val"]), light, args.method, candidates)
    if not any(report["recall"][0] is not None for report in val):
        parser.error("Se requieren defectos anotados en validación")
    index = max(range(len(val)), key=lambda i: val[i]["dice"][0] or 0)
    test = evaluate(Pairs(args.root, groups["test"]), light, args.method, [candidates[index]])[0]
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump({"method": args.method, "light": args.light, "thresholds": candidates[index],
                   "validation": val[index], "test": test, "splits": groups}, handle, indent=2)


if __name__ == "__main__":
    main()

