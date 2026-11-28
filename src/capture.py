import argparse
import hashlib
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import re
from time import monotonic

import cv2
import numpy as np

LOG = logging.getLogger(__name__)
PROPERTIES = {
    "width": cv2.CAP_PROP_FRAME_WIDTH, "height": cv2.CAP_PROP_FRAME_HEIGHT,
    "autofocus": cv2.CAP_PROP_AUTOFOCUS, "focus": cv2.CAP_PROP_FOCUS,
    "auto_exposure": cv2.CAP_PROP_AUTO_EXPOSURE, "exposure": cv2.CAP_PROP_EXPOSURE,
    "gain": cv2.CAP_PROP_GAIN, "auto_wb": cv2.CAP_PROP_AUTO_WB,
    "white_balance": cv2.CAP_PROP_WB_TEMPERATURE,
}


PROFILE_PROPERTIES = {
    "brillo": cv2.CAP_PROP_BRIGHTNESS, "contraste": cv2.CAP_PROP_CONTRAST,
    "matiz": cv2.CAP_PROP_HUE, "saturacion": cv2.CAP_PROP_SATURATION,
    "nitidez": cv2.CAP_PROP_SHARPNESS, "gamma": cv2.CAP_PROP_GAMMA,
    "balance_blanco": cv2.CAP_PROP_WB_TEMPERATURE,
    "compensacion_contraluz": cv2.CAP_PROP_BACKLIGHT,
    "ganancia": cv2.CAP_PROP_GAIN, "iris": cv2.CAP_PROP_IRIS,
    "exposicion": cv2.CAP_PROP_EXPOSURE,
}


def read_profiles(path):
    profiles = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(profiles, dict) or set(profiles) != {"difusa", "rasante"}:
        raise ValueError("Indicá perfiles difusa y rasante")
    if any(not isinstance(p, dict) or any(k not in PROFILE_PROPERTIES or type(v) is not int
                                         for k, v in p.items()) for p in profiles.values()):
        raise ValueError("Perfil de cámara inválido")
    if profiles["difusa"].keys() != profiles["rasante"].keys():
        raise ValueError("Ambos perfiles deben declarar los mismos controles")
    return profiles


class Camera:
    def __init__(self, index, settings=None, profiles=None):
        self.index = index
        self.settings_warnings = []
        self.profiles = profiles or {}
        self.device = cv2.VideoCapture(index, cv2.CAP_DSHOW) if self.profiles else cv2.VideoCapture(index)
        if self.profiles and not self.device.isOpened():
            self.device.release()
            self.device = cv2.VideoCapture(index)
        try:
            if not self.connected:
                raise OSError(f"No se pudo abrir la cámara {index}")
            self.device.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            for name, value in (settings or {}).items():
                if not self.device.set(PROPERTIES[name], value):
                    self.settings_warnings.append(name)
                    LOG.warning("La cámara no confirmó %s=%s", name, value)
            for name in ('autofocus', 'auto_exposure'):
                if name not in (settings or {}):
                    self.settings_warnings.append(name)
                    LOG.warning('No se solicitó bloquear %s', name)
            self.read()
        except Exception:
            self.close()
            raise
        LOG.info("Cámara %s abierta", index)

    @property
    def connected(self):
        return self.device.isOpened()

    def read(self):
        ok, frame = self.device.read()
        if not ok or frame is None or not frame.size:
            self.close()
            raise OSError(f"Sin fotograma de la cámara {self.index}")
        return frame

    def apply_profile(self, light):
        profile = self.profiles.get(light.casefold(), {})
        controls = []
        if "exposicion" in profile:
            controls.append(("exposición automática", cv2.CAP_PROP_AUTO_EXPOSURE, 0))
        if "balance_blanco" in profile:
            controls.append(("balance de blanco automático", cv2.CAP_PROP_AUTO_WB, 0))
        controls.extend((name, PROFILE_PROPERTIES[name], value) for name, value in profile.items())
        applied = {}
        for name, prop, value in controls:
            accepted = self.device.set(prop, value)
            actual = self.device.get(prop)
            if not accepted or actual != value:
                detail = f"{light}: {name} solicitado={value}, informado={actual:g}"
                self.settings_warnings.append(detail)
                LOG.warning("Cámara: %s", detail)
            applied[name] = actual
        return applied

    def settled(self, seconds):
        start = monotonic()
        frames = 0
        while True:
            frame = self.read()
            frames += 1
            elapsed = monotonic() - start
            if elapsed > 4.5:
                raise TimeoutError("La cámara excedió el tiempo de estabilización")
            if frames >= 4 and elapsed >= seconds:
                return frame

    def close(self):
        self.device.release()


@dataclass(frozen=True)
class LiveCapture:
    frames: tuple[np.ndarray, np.ndarray]
    timestamps: tuple[str, str]
    piece: str
    view: str


def capture_pair(camera, board, root, piece, view, seconds=0.6, *, return_live=False):
    if not all(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", value) for value in (piece, view)):
        raise ValueError("Usa identificadores alfanuméricos con guion o guion bajo")
    if not 0 < seconds <= 3:
        raise ValueError("Estabilización entre más de cero y tres segundos")
    folder = root / "raw" / piece
    folder.mkdir(parents=True, exist_ok=True)
    outputs = [folder / f"{view}_{light}.png" for light in ("diffuse", "raking")]
    metadata = folder / f"{view}.json"
    lock = folder / f"{view}.lock"
    with lock.open("x"):
        pass
    created = []
    try:
        if any(p.exists() for p in [*outputs, metadata]):
            raise FileExistsError(f"La vista {piece}/{view} ya existe o está incompleta")
        records, frames, profiles = [], [], {}
        try:
            board.send("REVISION")
            for command in ("LUZ_DIFUSA", "LUZ_RASANTE"):
                light = command.removeprefix("LUZ_")
                board.send("APAGAR_LUCES")
                profiles[light] = camera.apply_profile(light)
                board.send(command)
                frames.append(camera.settled(seconds).copy())
                records.append(datetime.now(timezone.utc).isoformat())
                if board.status()[0] != command.removeprefix("LUZ_"):
                    raise OSError("Arduino no mantiene la iluminación solicitada")
        finally:
            if board.connected:
                board.send("APAGAR_LUCES")
        if frames[0].shape != frames[1].shape:
            raise ValueError("La resolución cambió entre las fotografías")
        hashes = {}
        for path, frame in zip(outputs, frames):
            ok, encoded = cv2.imencode(".png", frame)
            if not ok:
                raise OSError(f"No se pudo codificar {path}")
            with path.open("xb") as handle:
                created.append(path)
                content = encoded.tobytes()
                handle.write(content)
                hashes[path.name] = hashlib.sha256(content).hexdigest()
        with metadata.open("x", encoding="utf-8") as handle:
            created.append(metadata)
            json.dump({"pieza": piece, "vista": view, "camara": camera.index,
                       "dimensiones_hwc": list(frames[0].shape),
                       "segundos_estabilizacion": seconds, "captura_confirmada": True,
                       "sha256": hashes, "ajustes_no_verificados": camera.settings_warnings, "perfiles_aplicados": profiles,
                       "capturas_utc": dict(zip((p.name for p in outputs), records)),
                       "propiedades": {k: camera.device.get(v) for k, v in PROPERTIES.items()}},
                      handle, indent=2)
        LOG.info("Par real guardado en %s/%s", piece, view)
        if return_live:
            return LiveCapture(tuple(frames), tuple(records), piece, view)
        return outputs
    except Exception:
        LOG.exception("Fallo al capturar %s/%s", piece, view)
        for path in created:
            path.unlink(missing_ok=True)
        raise
    finally:
        lock.unlink(missing_ok=True)


def configure_log():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s",
                        handlers=[logging.FileHandler("estacion.log", encoding="utf-8"),
                                  logging.StreamHandler()])


def main():
    from .serial_controller import Arduino

    parser = argparse.ArgumentParser(description="Capturar un par físico de fotografías")
    parser.add_argument("root", type=Path)
    parser.add_argument("piece")
    parser.add_argument("view")
    parser.add_argument("--port", required=True)
    parser.add_argument("--baud", type=int, default=115200)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--settle", type=float, default=0.6)
    parser.add_argument("--camera-settings", type=Path)
    args = parser.parse_args()
    configure_log()
    board = camera = None
    try:
        settings = json.loads(args.camera_settings.read_text(encoding="utf-8")) if args.camera_settings else {}
        board = Arduino(args.port, args.baud)
        camera = Camera(args.camera, settings)
        capture_pair(camera, board, args.root, args.piece, args.view, args.settle)
    except Exception:
        LOG.exception("Error de estación")
        if board and board.connected:
            try:
                board.send('ERROR')
            except OSError:
                LOG.exception('No se pudo confirmar el estado seguro')
        raise
    finally:
        if camera:
            camera.close()
        if board:
            board.close()


if __name__ == "__main__":
    main()

