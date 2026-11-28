import argparse
import json
from pathlib import Path
import re
import struct
import warnings

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

CLASSES = ("rebaba", "chatter", "rayadura")
LIGHTS = ("diffuse", "raking")
MODES = {"both": (0, 1), "diffuse": (0,), "raking": (1,)}


def identifier(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", value):
        raise ValueError(f"Identificador inválido: {value!r}")
    return value


def splits(path):
    groups = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(groups, dict) or set(groups) != {"train", "val", "test"} or any(
        not isinstance(group, list) or not group for group in groups.values()
    ):
        raise ValueError("splits.json debe contener listas no vacías train, val y test")
    if tuple(len(groups[name]) for name in ("train", "val", "test")) != (6, 2, 2):
        warnings.warn("La partición difiere de la referencia 6/2/2", stacklevel=2)
    ids = [identifier(piece).casefold() for group in groups.values() for piece in group]
    if len(ids) != len(set(ids)):
        raise ValueError("Pieza repetida en splits.json")
    return groups


def read_gray(path):
    try:
        data = np.fromfile(path, dtype=np.uint8)
        if not data[:8].tobytes() == PNG_SIGNATURE:
            raise ValueError(f'Formato PNG inválido: {path}')
        image = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    except (OSError, cv2.error) as exc:
        raise ValueError(f"No se pudo leer {path}") from exc
    if image is None or image.dtype != np.uint8:
        raise ValueError(f"PNG de 8 bits inválido: {path}")
    return image


PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def photo_pair(paths):
    photos = [read_gray(path) for path in paths]
    photos = [cv2.cvtColor(p, cv2.COLOR_BGR2GRAY) if p.ndim == 3 else p for p in photos]
    if len(photos) != 2 or photos[0].shape != photos[1].shape:
        raise ValueError("El par debe contener dos fotografías de igual dimensión")
    return np.stack(photos).astype(np.float32) / 255


def warn_coverage(positive, group):
    missing = [name for name, count in zip(CLASSES, positive) if not count]
    if missing:
        warnings.warn(f"{group} sin positivos anotados: {', '.join(missing)}", stacklevel=2)


def quality(photos):
    images = np.rint(photos * 255).astype(np.uint8)
    diagnostics = [{"nitidez_laplaciano": float(cv2.Laplacian(img, cv2.CV_64F).var()),
                    "fraccion_oscura": float((img <= 5).mean()),
                    "fraccion_saturada": float((img >= 250).mean())} for img in images]
    if min(images.shape[-2:]) >= 2:
        gradients = [cv2.magnitude(cv2.Sobel(img, cv2.CV_32F, 1, 0),
                                   cv2.Sobel(img, cv2.CV_32F, 0, 1)) for img in images]
        shift, response = cv2.phaseCorrelate(*gradients)
        if np.isfinite([*shift, response]).all():
            return {"luces": diagnostics, "desplazamiento_estimado_px": shift,
                    "respuesta_fase": response}
    return {"luces": diagnostics, "desplazamiento_estimado_px": None, "respuesta_fase": None}


class Pairs(Dataset):
    def __init__(self, root, pieces, channels=(0, 1)):
        self.root = root
        self.channels = list(channels)
        self.views = []
        self.cached = {}
        self.single_views = {}
        for piece in pieces:
            identifier(piece)
            folder = root / "raw" / piece
            names = [{p.stem.removesuffix("_" + light) for p in folder.glob(f"*_{light}.png")}
                     for light in LIGHTS]
            if not names[0] or names[0] != names[1]:
                raise ValueError(f"Pares ausentes o incompletos: {piece}")
            self.views.extend((piece, identifier(view)) for view in sorted(names[0]))
        self.set_stats([0] * len(channels), [1] * len(channels))

    def add_diffuse_view(self, piece, view, photo, masks):
        identifier(piece)
        identifier(view)
        key = (piece, view)
        if 0 not in self.channels or key in self.views or self.cached or len(masks) != len(CLASSES):
            raise ValueError("La vista adicional requiere entrada difusa, tres máscaras, sin duplicados y antes de activar la caché")
        self.views.append(key)
        self.single_views[key] = (photo, tuple(masks))

    def has_raking(self, index):
        return self.views[index] not in self.single_views

    def __len__(self):
        return len(self.views)

    def photo_paths(self, index):
        piece, view = self.views[index]
        if (piece, view) in self.single_views:
            return [self.single_views[piece, view][0]]
        return [self.root / "raw" / piece / f"{view}_{light}.png" for light in LIGHTS]

    def enable_cache(self, copies=1):
        estimate = 0
        for i in range(len(self)):
            with self.photo_paths(i)[0].open("rb") as handle:
                header = handle.read(24)
            if len(header) != 24 or header[:8] != PNG_SIGNATURE or header[12:16] != b"IHDR":
                raise ValueError(f"Cabecera PNG inválida: {self.photo_paths(i)[0]}")
            width, height = struct.unpack(">II", header[16:24])
            estimate += width * height * (4 * len(self.channels) + 3)
        print(f"Caché estimada: {estimate / 2**20:.1f} MiB por copia, {estimate * copies / 2**20:.1f} MiB total",
              flush=True)
        self.cached = {i: self.raw(i) for i in range(len(self))}

    def raw(self, index):
        if index in self.cached:
            return self.cached[index]
        piece, view = self.views[index]
        extra = self.single_views.get((piece, view))
        if extra:
            photo, paths = extra
            gray = read_gray(photo)
            gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY) if gray.ndim == 3 else gray
            photos = gray[None].astype(np.float32) / 255
            if len(self.channels) == 2:
                photos = np.concatenate((photos, np.zeros_like(photos)))
        else:
            photos = photo_pair(self.photo_paths(index))
            paths = [self.root / "masks" / piece / f"{view}_{label}.png" for label in CLASSES]
        masks = [read_gray(path) for path in paths]
        if any(x.shape != photos[0].shape for x in masks):
            raise ValueError(f"Dimensiones distintas o máscara no monocanal en {piece}/{view}")
        if any(not np.isin(mask, (0, 1, 255)).all() for mask in masks):
            raise ValueError(f"Máscara no binaria en {piece}/{view}")
        return photos[self.channels], np.stack(masks) > 0

    def __getitem__(self, index):
        photos, masks = self.raw(index)
        photos = (photos - self.mean) / self.std
        if len(self.channels) == 2 and not self.has_raking(index):
            photos[1] = 0
        return torch.from_numpy(photos), torch.from_numpy(masks.astype(np.float32))

    def set_stats(self, mean, std):
        self.mean = np.asarray(mean, dtype=np.float32).reshape(-1, 1, 1)
        self.std = np.asarray(std, dtype=np.float32).reshape(-1, 1, 1)


def training_stats(pairs, cap=50):
    total = np.zeros(len(pairs.channels))
    squares = np.zeros_like(total)
    positives = np.zeros(3, dtype=np.int64)
    pixels = 0
    observed = np.zeros(len(pairs.channels), dtype=np.int64)
    for i in range(len(pairs)):
        photos, masks = pairs.raw(i)
        available = len(pairs.channels) if pairs.has_raking(i) else 1
        total[:available] += photos[:available].sum((1, 2), dtype=np.float64)
        squares[:available] += np.square(photos[:available], dtype=np.float64).sum((1, 2))
        positives += masks.sum((1, 2))
        area = masks.shape[1] * masks.shape[2]
        observed[:available] += area
        pixels += area
    mean = total / observed
    std = np.sqrt(np.maximum(squares / observed - mean**2, 0))
    weights = np.ones(3, dtype=np.float32)
    np.divide(pixels - positives, positives, out=weights, where=positives > 0)
    return mean.tolist(), np.where(std < 1e-6, 1, std).tolist(), weights.clip(0.001, cap), positives.tolist()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Auditar pares y máscaras reales")
    parser.add_argument("root", type=Path)
    parser.add_argument("--quality", action="store_true")
    args = parser.parse_args()
    print("conjunto | piezas | vistas | piezas sanas | vistas por clase | píxeles por clase")
    for name, pieces in splits(args.root / "splits.json").items():
        pairs = Pairs(args.root, pieces)
        coverage = {piece: np.zeros(3, dtype=int) for piece in pieces}
        views_positive = np.zeros(3, dtype=int)
        for i, (piece, view) in enumerate(pairs.views):
            photos, masks = pairs.raw(i)
            count = masks.sum((1, 2))
            coverage[piece] += count
            views_positive += count > 0
            if args.quality:
                print(piece, view, json.dumps(quality(photos)))
        positives = sum(coverage.values())
        healthy = sum(not counts.any() for counts in coverage.values())
        print(f"{name} | {len(pieces)} | {len(pairs)} | {healthy} | "
              f"{dict(zip(CLASSES, views_positive.tolist()))} | {dict(zip(CLASSES, positives.tolist()))}")
        warn_coverage(positives, name)

