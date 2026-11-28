import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import io
import json
import math
from pathlib import Path

import cv2
import numpy as np
import torch

from .annotations import COLORS, write_overlay
from .dataset import CLASSES, LIGHTS, MODES, identifier, photo_pair, quality
from .model import UNet
from .train import full_logits


def file_hash(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def clean(prediction, areas):
    masks = []
    for channel, minimum in zip(prediction.numpy(), areas):
        _, labels, stats, _ = cv2.connectedComponentsWithStats(channel.astype(np.uint8))
        keep = stats[:, cv2.CC_STAT_AREA] >= minimum
        keep[0] = False
        masks.append(keep[labels])
    return torch.from_numpy(np.stack(masks))


def validate_calibration(calibration, digest):
    if not isinstance(calibration, dict):
        raise ValueError('La calibración debe ser un objeto JSON')
    thresholds, areas = calibration.get("thresholds", []), calibration.get("areas", [])
    if (calibration.get("checkpoint_sha256") != digest
            or not isinstance(thresholds, list) or not isinstance(areas, list)
            or len(thresholds) != 3 or len(areas) != 3
            or any(type(x) not in (float, int) or not 0 < x < 1 for x in thresholds)
            or any(type(x) is not int or x < 1 for x in areas)):
        raise ValueError("Calibración inválida o asociada a otro checkpoint")
    return thresholds, areas


def load_checkpoint(path):
    content = path.read_bytes()
    digest = hashlib.sha256(content).hexdigest()
    checkpoint = torch.load(io.BytesIO(content), map_location="cpu", weights_only=True)
    if (not isinstance(checkpoint, dict) or checkpoint.get("sanity") is not False
            or type(checkpoint.get("epoch")) is not int or checkpoint["epoch"] < 1):
        raise ValueError("Se requiere un checkpoint de entrenamiento principal")
    mode = checkpoint.get("mode")
    if mode not in MODES:
        raise ValueError("Modalidad de entrada inválida")
    channels = MODES[mode]
    config = checkpoint["config"]
    if config.get("in_channels") != len(channels):
        raise ValueError("Modalidad incompatible con los canales del modelo")
    for name in ("mean", "std"):
        values = checkpoint[name]
        if (len(values) != len(channels) or not all(math.isfinite(x) for x in values)
                or (name == "std" and min(values) <= 0)):
            raise ValueError(f"Estadísticas inválidas: {name}")
    return checkpoint, digest


@dataclass(frozen=True)
class ViewResult:
    piece: str
    view: str
    checkpoint_sha256: str
    calibration_sha256: str | None
    capture_valid: bool
    detected: bool
    output: Path


class Inspector:
    def __init__(self, checkpoint_path, calibration_path, device="auto"):
        checkpoint, self.digest = load_checkpoint(checkpoint_path)
        self.calibration_digest = None
        if calibration_path is None:
            self.thresholds = [0.5, 0.5, 0.5]
            self.areas = [1, 1, 1]
        else:
            raw_calibration = calibration_path.read_bytes()
            self.thresholds, self.areas = validate_calibration(json.loads(raw_calibration), self.digest)
            self.calibration_digest = hashlib.sha256(raw_calibration).hexdigest()
        self.mode = checkpoint["mode"]
        self.name = checkpoint_path.name
        self.channels = list(MODES[self.mode])
        self.mean = np.asarray(checkpoint["mean"], dtype=np.float32)[:, None, None]
        self.std = np.asarray(checkpoint["std"], dtype=np.float32)[:, None, None]
        self.device = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
        self.model = UNet(**checkpoint["config"])
        self.model.load_state_dict(checkpoint["model"], strict=True)
        self.model.to(self.device).eval()

    def inspect(self, paths, piece, view, output, *, metadata=None, reviewed=False, automatic_review=False):
        photos = photo_pair(paths)
        capture_verified = False
        if metadata is not None:
            record = json.loads(metadata.read_text(encoding="utf-8"))
            hashes = {path.name: file_hash(path) for path in paths}
            if (record.get("pieza") != piece or record.get("vista") != view
                    or record.get("sha256") != hashes
                    or record.get("dimensiones_hwc", [])[:2] != list(photos.shape[-2:])
                    or record.get("captura_confirmada") is not True):
                raise ValueError("Metadatos de captura incompatibles con las fotografías")
            capture_verified = True
        return self._inspect_photos(photos, piece, view, output, capture_verified=capture_verified,
                                    reviewed=reviewed, automatic_review=automatic_review)

    def inspect_live(self, capture, output, *, automatic_review=False):
        from .capture import LiveCapture
        if not isinstance(capture, LiveCapture) or len(capture.frames) != 2:
            raise ValueError("Se requieren dos fotogramas nuevos de la cámara")
        frames = capture.frames
        if any(frame.dtype != np.uint8 or frame.ndim not in (2, 3) or not frame.size
               for frame in frames) or frames[0].shape != frames[1].shape:
            raise ValueError("Fotogramas de cámara incompatibles")
        photos = np.stack([cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
                           for frame in frames]).astype(np.float32) / 255
        return self._inspect_photos(photos, capture.piece, capture.view, output, capture_verified=True,
                                    automatic_review=automatic_review, live_timestamps=capture.timestamps)

    def _inspect_photos(self, photos, piece, view, output, *, capture_verified, reviewed=False,
                        automatic_review=False, live_timestamps=None):
        identifier(piece)
        identifier(view)
        diagnostics = quality(photos)
        capture_valid = False
        if capture_verified:
            shift = diagnostics["desplazamiento_estimado_px"]
            response = diagnostics["respuesta_fase"]
            automatic_valid = (automatic_review and shift is not None and response is not None
                               and response >= 0.30 and math.hypot(*shift) <= 4
                               and all(entry["nitidez_laplaciano"] >= 10
                                       and entry["fraccion_saturada"] < 0.12
                                       for entry in diagnostics["luces"]))
            capture_valid = (reviewed or automatic_valid) and all(
                entry["nitidez_laplaciano"] > 0
                and max(entry["fraccion_oscura"], entry["fraccion_saturada"]) < 0.98
                for entry in diagnostics["luces"])
        image = torch.from_numpy((photos[self.channels] - self.mean) / self.std)
        with torch.inference_mode():
            logits = full_logits(self.model, image[None].to(self.device))[0].cpu()
            if not torch.isfinite(logits).all():
                raise ValueError("Logits no finitos durante la inspección")
            probabilities = logits.sigmoid()
            masks = clean(probabilities >= torch.tensor(self.thresholds)[:, None, None], self.areas).numpy()
        output.mkdir(parents=True, exist_ok=False)
        details = {}
        for label, color, mask, probability in zip(CLASSES, COLORS, masks, probabilities):
            ok, encoded = cv2.imencode(".png", mask.astype(np.uint8) * 255)
            if not ok:
                raise OSError(f"No se pudo guardar la máscara {label}")
            (output / f"{label}.png").write_bytes(encoded.tobytes())
            components, _ = cv2.connectedComponents(mask.astype(np.uint8))
            details[label] = {"deteccion": bool(mask.any()), "area_px": int(mask.sum()),
                              "componentes": components - 1, "probabilidad_maxima": float(probability.max())}
            for light, photo in zip(LIGHTS, photos):
                write_overlay(output / f"{light}_{label}.png", photo, mask, color, label)
        result = {"pieza": piece, "vista": view, "modelo": self.name, "modalidad": self.mode,
                  "checkpoint_sha256": self.digest, "calibracion_sha256": self.calibration_digest,
                  "modo_decision": "calibrado" if self.calibration_digest else "revision_exploratoria",
                  "umbrales": self.thresholds, "areas_minimas_px": self.areas,
                  "origen_imagenes": "camara_en_memoria" if live_timestamps else "archivos",
                  "capturas_utc": live_timestamps,
                  "fecha_utc": datetime.now(timezone.utc).isoformat(),
                  "captura_valida": capture_valid, "calidad_captura": diagnostics, "clases": details,
                  "advertencia": "Las superficies fuera de las vistas inspeccionadas quedan sin evaluar."}
        (output / "resultado.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        return ViewResult(piece, view, self.digest, self.calibration_digest, capture_valid, bool(masks.any()), output)


def main():
    parser = argparse.ArgumentParser(description="Segmentar un par real con una U-Net entrenada y calibrada")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("calibration", type=Path)
    parser.add_argument("piece", type=identifier)
    parser.add_argument("view", type=identifier)
    parser.add_argument("output", type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--root", type=Path)
    source.add_argument("--photos", type=Path, nargs=2, metavar=("DIFUSA", "RASANTE"))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    paths = args.photos or [args.root / "raw" / args.piece / f"{args.view}_{light}.png" for light in LIGHTS]
    Inspector(args.checkpoint, args.calibration, args.device).inspect(paths, args.piece, args.view, args.output)


if __name__ == "__main__":
    main()

