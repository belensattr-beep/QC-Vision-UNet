import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from .annotations import write_overlay
from .dataset import CLASSES, LIGHTS, MODES, Pairs, splits, warn_coverage
from .infer import clean, load_checkpoint, validate_calibration
from .metrics import confusion, summarize
from .model import UNet
from .train import full_logits


def objects(prediction, target):
    _, labels = cv2.connectedComponents(target.numpy().astype(np.uint8))
    return len(np.unique(labels[prediction.numpy() & (labels > 0)])), int(labels.max())


def outcomes(records):
    result = {"tp": 0, "tn": 0, "fp": 0, "fn": 0}
    for actual, detected in records:
        result[("t" if actual == detected else "f") + ("p" if detected else "n")] += 1
    healthy = result["tn"] + result["fp"]
    defective = result["tp"] + result["fn"]
    result["false_positive_rate"] = result["fp"] / healthy if healthy else None
    result["false_negative_rate"] = result["fn"] / defective if defective else None
    return result


def main():
    parser = argparse.ArgumentParser(description="Calibración en validación o evaluación congelada en test")
    parser.add_argument("root", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("calibration", type=Path)
    parser.add_argument("--test", type=Path, metavar="INFORME_JSON")
    parser.add_argument("--gallery", type=Path, metavar="CARPETA_NUEVA")
    args = parser.parse_args()
    if args.gallery and not args.test:
        parser.error("La galería requiere --test")
    if args.test and args.test.exists():
        parser.error("El informe ya existe")
    checkpoint, digest = load_checkpoint(args.checkpoint)
    groups = splits(args.root / "splits.json")
    if groups != checkpoint["splits"]:
        parser.error("La partición difiere del entrenamiento")
    pairs = Pairs(args.root, groups["test" if args.test else "val"], MODES[checkpoint["mode"]])
    pairs.set_stats(checkpoint["mean"], checkpoint["std"])
    model = UNet(**checkpoint["config"])
    model.load_state_dict(checkpoint["model"])
    model.eval()
    if args.test:
        calibration = json.loads(args.calibration.read_text(encoding="utf-8"))
        thresholds, areas = validate_calibration(calibration, digest)
        candidates = [(thresholds, areas)]
    else:
        candidates = [([threshold] * 3, [area] * 3)
                      for threshold in (0.2, 0.35, 0.5, 0.65, 0.8) for area in (1, 4, 16)]
    counts = torch.zeros(len(candidates), 3, 3, dtype=torch.int64)
    views = []
    hits = np.zeros((3, 2), dtype=int)
    if args.gallery:
        args.gallery.mkdir(parents=True, exist_ok=False)
        gallery_pairs = Pairs(args.root, groups["test"])
    with torch.inference_mode():
        for index, (piece, view) in enumerate(pairs.views):
            photos, target = pairs[index]
            probabilities = full_logits(model, photos[None])[0].sigmoid()
            if not torch.isfinite(probabilities).all():
                raise ValueError(f"Predicción inválida en {piece}/{view}")
            for i, (thresholds, areas) in enumerate(candidates):
                prediction = clean(probabilities >= torch.tensor(thresholds)[:, None, None], areas)
                current = confusion(prediction[None], target[None])
                counts[i] += current
                if args.test:
                    hits += np.asarray([objects(p, t) for p, t in zip(prediction, target)])
                    if args.gallery:
                        photos_real, _ = gallery_pairs.raw(index)
                        folder = args.gallery / piece / view
                        folder.mkdir(parents=True)
                        for label, predicted, actual in zip(CLASSES, prediction.numpy(), target.numpy().astype(bool)):
                            categories = (("TP", predicted & actual, (60, 220, 60)),
                                          ("FP", predicted & ~actual, (0, 130, 255)),
                                          ("FN", ~predicted & actual, (230, 60, 230)))
                            for name, mask, color in categories:
                                if mask.any():
                                    for light, photo in zip(LIGHTS, photos_real):
                                        path = folder / f"{light}_{label}_{name}.png"
                                        write_overlay(path, photo, mask, color, f"{label} {name}")
                    views.append({"piece": piece, "view": view, "actual": bool(target.any()),
                                  "detected": bool(prediction.any()), "counts": current.tolist()})
    if args.test:
        warn_coverage(counts[0, 0] + counts[0, 2], 'test')
        grouped = {}
        for item in views:
            actual, detected = grouped.get(item["piece"], (False, False))
            grouped[item["piece"]] = (actual or item["actual"], detected or item["detected"])
        report = {"checkpoint_sha256": digest, "mode": checkpoint["mode"], "splits": groups,
                  "classes": CLASSES, "pixel": summarize(counts[0]),
                  "objects": {label: dict(zip(("matched", "total"), pair.tolist()))
                              for label, pair in zip(CLASSES, hits)},
                  "views": views, "view_confusion": outcomes((v["actual"], v["detected"]) for v in views),
                  "piece_observed_views_confusion": outcomes(grouped.values())}
        path = args.test
    else:
        tp, fp, fn = counts.unbind(1)
        if not ((tp + fn)[0] > 0).all():
            parser.error("Validación requiere positivos reales de cada clase para calibrar las tres")
        scores = 5 * tp / (5 * tp + 4 * fn + fp)
        indices = scores.argmax(dim=0).tolist()
        report = {"checkpoint_sha256": digest,
                  "thresholds": [candidates[i][0][c] for c, i in enumerate(indices)],
                  "areas": [candidates[i][1][c] for c, i in enumerate(indices)]}
        path = args.calibration
    with path.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()

