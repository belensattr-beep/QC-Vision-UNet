import argparse
from pathlib import Path

import cv2
import numpy as np

from .dataset import CLASSES, Pairs, identifier

COLORS = ((30, 130, 255), (80, 220, 80), (230, 80, 210))


def write_overlay(path, gray, mask, color, label):
    base = cv2.cvtColor(np.rint(gray * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    canvas = base.copy()
    canvas[mask] = color
    cv2.addWeighted(canvas, 0.55, base, 0.45, 0, canvas)
    cv2.putText(canvas, label, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    ok, encoded = cv2.imencode(".png", canvas)
    if not ok:
        raise OSError(f"No se pudo generar {path}")
    with path.open("xb") as handle:
        handle.write(encoded.tobytes())


def main():
    parser = argparse.ArgumentParser(description="Revisar máscaras sobre las dos fotografías reales")
    parser.add_argument("root", type=Path)
    parser.add_argument("piece")
    parser.add_argument("view")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    pairs = Pairs(args.root, [identifier(args.piece)])
    try:
        index = pairs.views.index((args.piece, args.view))
    except ValueError:
        parser.error("La vista no existe para esa pieza")
    photos, masks = pairs.raw(index)
    args.output.mkdir(parents=True, exist_ok=False)
    for light, photo in zip(("diffuse", "raking"), photos):
        for label, mask, color in zip(CLASSES, masks, COLORS):
            write_overlay(args.output / f"{light}_{label}.png", photo, mask, color, label)


if __name__ == "__main__":
    main()

