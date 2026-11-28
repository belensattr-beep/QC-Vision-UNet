import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import json
import logging
from pathlib import Path
from threading import Event
from uuid import uuid4

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (QApplication, QFrame, QHBoxLayout, QLabel, QLineEdit,
                               QPushButton, QSizePolicy, QSpinBox, QVBoxLayout, QWidget)

from .capture import Camera, capture_pair, configure_log, read_profiles
from .serial_controller import Arduino
from .dataset import CLASSES, identifier
from .infer import Inspector
from .inspection import Inspection

LOG = logging.getLogger(__name__)
DEFAULT_CHECKPOINT = Path(__file__).resolve().parents[1] / "runs" / "both_01" / "best.pt"
DEFAULT_PROFILES = Path(__file__).resolve().parents[1] / "configs" / "perfiles_camara.json"


STATION_STYLE = """
QWidget { color: #e5edf6; font-family: "Segoe UI"; font-size: 12px; }
QWidget#station, QScrollArea, QScrollArea > QWidget > QWidget { background: #111823; }
QScrollArea { border: none; }
QFrame#panel { background: #192535; border: 1px solid #2b3b50; border-radius: 10px; }
QLabel { background: transparent; }
QLabel#title { font-size: 27px; font-weight: 700; }
QLabel#section { color: #d6e5f2; font-size: 13px; font-weight: 650; }
QLabel#connection { color: #b8d6ec; background: #1a293c; border: 1px solid #32465d;
                    border-radius: 8px; padding: 7px 10px; }
QLabel#result { color: #f1d39a; font-weight: 700; }
QLabel#preview { background: #0d1520; color: #9eafc0; border: 1px solid #2b3b50;
                 border-radius: 7px; }
QLineEdit, QSpinBox { background: #111b29; border: 1px solid #384c60;
                      border-radius: 5px; padding: 4px 6px; min-height: 18px; }
QLineEdit:focus, QSpinBox:focus { border-color: #64cbd7; }
QPushButton { background: #26364a; border: 1px solid #3b5068; color: #e9f2fa;
              border-radius: 6px; padding: 4px 8px; min-height: 18px; font-weight: 600; }
QPushButton:hover { background: #334962; }
QPushButton:pressed { background: #1d2b3c; }
QPushButton#primary { background: #86dce6; border-color: #86dce6; color: #10242e; }
QPushButton#primary:hover { background: #a6edf3; }
QPushButton#demo { background: #f2c878; border-color: #f2c878; color: #32260e; }
QPushButton#demo:hover { background: #f8d996; }
QPushButton:disabled, QPushButton#primary:disabled, QPushButton#demo:disabled {
    background: #253142; border-color: #344457; color: #8597ab;
}
QCheckBox { color: #c8d7e7; spacing: 6px; }
QScrollBar:vertical { background: #111823; width: 7px; }
QScrollBar::handle:vertical { background: #465973; border-radius: 3px; min-height: 20px; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0px; }
"""


class Station(QWidget):
    def __init__(self, root, settings, seconds, baud=115200, required_views=(), profiles=None):
        super().__init__()
        self.setWindowTitle("Control de calidad · Estación de captura")
        self.root, self.settings, self.seconds = root, settings, seconds
        self.board = self.camera = self.pending = None
        self.background_pending = False
        self.queued_action = None
        self.output_status = None
        self.show_live = True
        self.baud = baud
        self.required_views = tuple(required_views)
        self.profiles = profiles
        self.inspector = self.inspection = self.latest = None
        self.cancelled = Event()
        self.decision_status = 'REVISION'
        self.needs_safe_error = False
        self.worker = ThreadPoolExecutor(max_workers=1)
        self.resize(920, 650)
        self.setMinimumSize(700, 530)
        self.setObjectName("station")
        self.setStyleSheet(STATION_STYLE)
        self.buttons = []
        self.decision_piece = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(22, 18, 22, 18)
        layout.setSpacing(12)
        title = QLabel("Inspección de piezas")
        title.setObjectName("title")
        layout.addWidget(title)

        connection = QHBoxLayout()
        connection.addWidget(QLabel("Arduino"))
        self.port = QLineEdit("COM5")
        self.port.setMaximumWidth(105)
        connection.addWidget(self.port)
        connection.addWidget(QLabel("Cámara"))
        self.index = QSpinBox()
        self.index.setRange(0, 32)
        self.index.setValue(2)
        connection.addWidget(self.index)
        self.add_button(connection, "Conectar", self.connect_devices)
        self.connections = QLabel("Arduino y cámara desconectados")
        self.connections.setWordWrap(True)
        connection.addWidget(self.connections, 1)
        layout.addLayout(connection)

        capture = self.add_button(layout, "Capturar y analizar", self.take_pair)
        capture.setObjectName("primary")
        capture.setMinimumHeight(44)
        result = self.section(layout, "Resultado")
        self.result_state = QLabel("En espera")
        self.result_state.setObjectName("result")
        self.model_state = QLabel("Cargando modelo…")
        self.message = QLabel("Conectá los dispositivos y colocá la pieza.")
        for label in (self.result_state, self.model_state, self.message):
            label.setWordWrap(True)
            result.addWidget(label)

        captures = QHBoxLayout()
        self.photos = [self.preview(captures, title, "Sin captura", 145)
                       for title in ("Luz difusa", "Luz rasante")]
        layout.addLayout(captures, 3)
        masks = QHBoxLayout()
        self.masks = [self.preview(masks, name.capitalize(), "Sin análisis", 92)
                      for name in CLASSES]
        layout.addLayout(masks, 2)
        self.poll = QTimer(self, interval=80)
        self.poll.timeout.connect(self.finish)
        self.poll.start()
        self.heartbeat = QTimer(self, interval=250)
        self.heartbeat.timeout.connect(self.check_devices)
        self.heartbeat.start()

    @staticmethod
    def section(parent, title):
        panel = QFrame()
        panel.setObjectName("panel")
        contents = QVBoxLayout(panel)
        contents.setContentsMargins(12, 10, 12, 11)
        contents.setSpacing(7)
        heading = QLabel(title)
        heading.setObjectName("section")
        contents.addWidget(heading)
        parent.addWidget(panel)
        return contents

    def preview(self, parent, title, placeholder, height):
        card = self.section(parent, title)
        label = QLabel(placeholder)
        label.setObjectName("preview")
        label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        label.setMinimumHeight(height)
        label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Expanding)
        card.addWidget(label, 1)
        return label

    def make_button(self, title, callback):
        button = QPushButton(title)
        button.clicked.connect(lambda checked=False: callback())
        self.buttons.append(button)
        return button

    def add_button(self, layout, title, callback):
        button = self.make_button(title, callback)
        layout.addWidget(button)
        return button

    def submit(self, action, *args, background=False):
        if self.pending is not None:
            if background or not self.background_pending or self.queued_action is not None:
                return
            self.queued_action = (action, args)
        else:
            self.pending = self.worker.submit(action, *args)
            self.background_pending = background
        if not background:
            for button in self.buttons:
                button.setEnabled(False)

    def connect_devices(self):
        self.show_live = True
        self.heartbeat.setInterval(250)
        self.submit(self.connect_work, self.port.text().strip(), self.index.value())

    def connect_work(self, port, index):
        self.disconnect_work()
        errors = []
        for name, factory in (("board", lambda: Arduino(port, self.baud)), ("camera", lambda: Camera(index, self.settings, self.profiles))):
            try:
                setattr(self, name, factory())
            except Exception as exc:
                LOG.exception("Error al conectar %s", name)
                errors.append(str(exc))
        return " · ".join(errors) if errors else "Conexiones confirmadas"

    def disconnect_work(self):
        self.inspection = self.latest = None
        self.decision_status = 'REVISION'
        if self.camera:
            self.camera.close()
            self.camera = None
        if self.board:
            board, self.board = self.board, None
            board.close()
        return "Estación desconectada"

    def check_devices(self):
        if any(device and device.connected for device in (self.board, self.camera)):
            self.submit(self.status_work, self.show_live, background=True)

    def status_work(self, preview=False):
        frame = None
        if self.camera and self.camera.connected:
            try:
                current = self.camera.read()
                if preview:
                    frame = current
            except OSError:
                if self.board and self.board.connected:
                    self.board.send("REVISION")
                    self.board.send("APAGAR_LUCES")
                raise
        if self.board and self.board.connected:
            status = self.board.status()
            if self.decision_status in ("ACEPTAR", "RECHAZAR") and status[1] != self.decision_status:
                self.inspection = None
                self.decision_status = "REVISION"
                raise OSError("Arduino perdió el estado de señalización")
            return ("heartbeat", status, frame)
        return ("heartbeat", ("—", "—"), frame)

    def take_pair(self):
        if self.pending is not None and not self.background_pending:
            return
        self.cancelled.clear()
        self.show_live = False
        self.heartbeat.setInterval(1000)
        for label in self.photos:
            label.setToolTip("")
            label.setText("Tomando foto nueva…")
        for label in self.masks:
            label.setText("Sin análisis")
        self.message.setText("Capturando con luz difusa y rasante…")
        self.submit(self.capture_and_analyze)

    def capture_and_analyze(self):
        if not self.inspector:
            raise ValueError("El modelo todavía no está disponible")
        piece = self.inspection.piece if self.inspection else f"inspeccion_{uuid4().hex[:10]}"
        view = "v01"
        if (not self.inspection and self.inspector.calibration_digest
                and self.inspector.mode == "both" and self.required_views):
            self.start_work(piece, self.required_views)
        if self.inspection:
            view = next(view for view in self.required_views if view not in self.inspection.results)
        capture = self.capture_work(piece, view)
        _, result, message = self.analyze_work(automatic_review=True)
        if self.inspection:
            if result.capture_valid:
                following = next(view for view in self.required_views if view not in self.inspection.results)
                message += f" · Colocá la vista {following} y volvé a capturar."
            else:
                # Conserva el par no válido en el registro y permite iniciar una inspección nueva.
                self.inspection = None
                message += " · Volvé a colocar la pieza y repetí la captura."
        if self.decision_status == "REVISION":
            self.output_status = self.board.review_warning()
        return ("captured", capture, result, message)

    def capture_work(self, piece, view):
        if not all(device and device.connected for device in (self.camera, self.board)):
            raise OSError("Conecta el Arduino y la cámara para capturar")
        self.latest = None
        self.decision_status = "REVISION"
        self.board.send("REVISION")
        if self.inspection and (piece != self.inspection.piece or view not in self.inspection.required):
            raise ValueError("La captura no pertenece a las vistas de la inspección activa")
        self.latest = capture_pair(self.camera, self.board, self.root / "inspections" / "captures",
                                   piece, view, self.seconds, return_live=True)
        return self.latest

    def set_review(self):
        self.inspection = None
        self.decision_status = "REVISION"
        if self.board and self.board.connected:
            self.board.send("REVISION")
            self.board.send("APAGAR_LUCES")

    def load_model(self, checkpoint, calibration):
        self.set_review()
        self.inspector = None
        self.inspector = Inspector(checkpoint, calibration)
        return ("Checkpoint y calibración compatibles" if calibration else
                "Modelo cargado para revisión visual · umbral de referencia 0,50")

    def start_work(self, piece, required):
        if not (self.inspector and self.inspector.mode == "both" and self.inspector.calibration_digest):
            raise ValueError("La inspección automática requiere el modelo calibrado de ambas luces")
        if not all(device and device.connected for device in (self.camera, self.board)):
            raise OSError("Conectá webcam y Arduino")
        self.inspection = Inspection(identifier(piece), frozenset(required), self.inspector.digest,
                                     self.inspector.calibration_digest)

    def analyze_work(self, automatic_review=False):
        if not self.inspector or not self.latest:
            raise ValueError("Carga un modelo y captura una vista")
        active = self.inspection
        if active:
            if self.cancelled.is_set() or not all(d and d.connected for d in (self.board, self.camera)):
                raise OSError("La inspección fue detenida o perdió la conexión")
            self.board.send("REVISION")
            self.decision_status = "REVISION"
        capture = self.latest
        piece, view = capture.piece, capture.view
        output = self.root / "inspections" / piece / view / uuid4().hex
        result = self.inspector.inspect_live(capture, output,
                                             automatic_review=automatic_review and active is not None)
        report = json.loads((result.output / "resultado.json").read_text(encoding="utf-8"))
        found = [name for name in CLASSES if report["clases"][name]["deteccion"]]
        detections = ", ".join(found) if found else "sin defectos detectados"
        message = f"{piece}/{view} · Predicción: {detections}"
        if not self.inspector.calibration_digest:
            message += " · Revisión, sin calibración"
        elif not active:
            message += " · Revisión, falta confirmar la cobertura"
        elif not result.capture_valid:
            message += " · No se pudo validar la captura"
        decision = "REVISION"
        if active and result.capture_valid and not self.cancelled.is_set():
            # Un frame nuevo comprueba la cámara sin sustituir las capturas archivadas.
            self.camera.read()
            active.record(result)
            if not self.cancelled.is_set():
                decision = self.board.signal(active)
                self.decision_status = decision
                self.output_status = ("OFF", decision)
                self.decision_piece = piece
                message = f"{message} · {decision} · {len(active.results)}/{len(active.required)} vistas"
                LOG.info("Inspección %s %s %s %s", piece, decision, active.checkpoint, sorted(active.results))
                if decision != "REVISION":
                    (output / "decision_pieza.json").write_text(
                        json.dumps({"pieza": piece, "decision": decision, "vistas": sorted(active.results),
                                    "checkpoint": active.checkpoint, "calibracion": active.calibration}),
                        encoding="utf-8")
                    self.inspection = None
        return ("analysis", result, message)

    @staticmethod
    def show_frame(label, frame):
        height, width = frame.shape[:2]
        fmt = QImage.Format.Format_BGR888 if frame.ndim == 3 else QImage.Format.Format_Grayscale8
        image = QImage(frame.data, width, height, frame.strides[0], fmt)
        label.setPixmap(QPixmap.fromImage(image).scaled(
            label.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))

    @staticmethod
    def show_image(label, path):
        pixmap = QPixmap(str(path))
        label.setPixmap(pixmap.scaled(label.size(), Qt.AspectRatioMode.KeepAspectRatio,
                                     Qt.TransformationMode.SmoothTransformation))

    def finish(self):
        if self.pending is None or not self.pending.done():
            return
        background = self.background_pending
        try:
            result = self.pending.result()
            if isinstance(result, tuple) and result[0] == "captured":
                _, capture, analysis, message = result
                local = timezone(timedelta(hours=-4))
                captured = [datetime.fromisoformat(at).astimezone(local) for at in capture.timestamps]
                for label, frame, stamp in zip(self.photos, capture.frames, captured):
                    self.show_frame(label, frame)
                    label.setToolTip(f"Captura nueva · {stamp:%H:%M:%S.%f}"[:-3])
                message = f"Tomadas ahora · {captured[0]:%H:%M:%S} difusa / {captured[1]:%H:%M:%S} rasante · {message}"
                for label, name in zip(self.masks, CLASSES):
                    if analysis:
                        self.show_image(label, analysis.output / f"diffuse_{name}.png")
                    else:
                        label.setText("Sin análisis")
                self.message.setText(message)
            elif isinstance(result, tuple) and result[0] == "heartbeat":
                self.output_status = result[1] if result[1][0] != "—" else None
                frame = result[2]
                if self.show_live and frame is not None:
                    label = self.photos[0]
                    self.show_frame(label, frame)
                    label.setToolTip("Vista en vivo de la cámara")
                    self.photos[1].setText("Vista en vivo activa · pulsá Capturar y analizar")
            elif isinstance(result, tuple) and result[0] == "status":
                self.output_status = result[1]
                if len(result) == 3:
                    self.message.setText(result[2])
            elif isinstance(result, tuple):
                _, analysis, message = result
                for label, name in zip(self.masks, CLASSES):
                    self.show_image(label, analysis.output / f"diffuse_{name}.png")
                self.message.setText(message)
            elif result is not None:
                self.message.setText(result)
        except Exception as exc:
            LOG.exception("Error de estación")
            self.message.setText(f"Revisión · {exc}")
            self.inspection = None
            self.decision_status = "REVISION"
            self.cancelled.set()
            self.needs_safe_error = bool(self.board and self.board.connected)
        finally:
            self.pending = None
            self.background_pending = False
            if not background:
                for button in self.buttons:
                    button.setEnabled(True)
            board_connected = bool(self.board and self.board.connected)
            board = "conectado" if board_connected else "desconectado"
            camera = "conectada" if self.camera and self.camera.connected else "desconectada"
            if not board_connected:
                self.output_status = None
            light = ""
            if self.output_status:
                illumination, indicator = self.output_status
                light = (f" · Relé difuso {'ON' if illumination == 'DIFUSA' else 'OFF'}"
                         f" · Relé rasante {'ON' if illumination == 'RASANTE' else 'OFF'}"
                         f" · Verde {'ON' if indicator in ('ACEPTAR', 'DIAG_VERDE') else 'OFF'}"
                         f" · Rojo {'ON' if indicator in ('RECHAZAR', 'DIAG_ROJO', 'AVISO_REVISION') else 'OFF'}")
            connection_text = f"Arduino {board} · Cámara {camera}{light}"
            if self.connections.text() != connection_text:
                self.connections.setText(connection_text)
            states = {"ACEPTAR": "Aceptada · LED verde", "RECHAZAR": "Rechazada · LED rojo"}
            if self.decision_status in states:
                outcome = states[self.decision_status]
            elif self.output_status == ("OFF", "AVISO_REVISION"):
                outcome = "Revisión · LED rojo de aviso"
            else:
                outcome = "En espera / revisión"
            self.result_state.setText(outcome)
            if self.inspector:
                mode = "calibrado" if self.inspector.calibration_digest else "revisión visual, sin calibrar"
                model_text = f"U-Net · {self.inspector.name} · {mode}"
            else:
                model_text = "Sin modelo entrenado · Inspección automática no disponible"
            if self.model_state.text() != model_text:
                self.model_state.setText(model_text)
            queued, self.queued_action = self.queued_action, None
            if self.needs_safe_error:
                self.needs_safe_error = False
                self.cancelled.clear()
                self.submit(self.board.send, "ERROR")
            elif self.cancelled.is_set():
                self.cancelled.clear()
                self.submit(self.set_review)
            elif queued is not None:
                action, args = queued
                self.submit(action, *args)

    def closeEvent(self, event):
        if self.pending is not None and not self.pending.done():
            event.ignore()
            self.message.setText("Espera a que termine la operación en curso")
            return
        self.heartbeat.stop()
        try:
            self.worker.submit(self.disconnect_work).result()
        except OSError:
            LOG.exception("Fallo al cerrar la estación")
        finally:
            self.worker.shutdown()
        event.accept()


def main():
    parser = argparse.ArgumentParser(description="Interfaz de adquisición física")
    parser.add_argument("--root", type=Path, default=Path("data"))
    parser.add_argument("--camera-settings", type=Path)
    parser.add_argument("--settle", type=float, default=2.5)
    parser.add_argument("--profiles", type=Path, default=DEFAULT_PROFILES)
    parser.add_argument("--baud", type=int, default=115200)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--required-views", nargs="+", type=identifier, default=(),
                        help="Vistas de un protocolo de cobertura ya establecido, en orden")
    args = parser.parse_args()
    if not 0 < args.settle <= 3:
        parser.error("Estabilización entre más de cero y tres segundos")
    if args.required_views and (not args.calibration or len(args.required_views) < 2
                                or len({v.casefold() for v in args.required_views}) != len(args.required_views)):
        parser.error("--required-views requiere calibración y al menos dos vistas distintas")
    settings = json.loads(args.camera_settings.read_text(encoding="utf-8")) if args.camera_settings else {}
    profiles = read_profiles(args.profiles) if args.profiles.exists() else None
    configure_log()
    app = QApplication([])
    window = Station(args.root, settings, args.settle, args.baud, args.required_views, profiles)
    window.show()
    if args.checkpoint.is_file() or args.checkpoint != DEFAULT_CHECKPOINT or args.calibration:
        window.submit(window.load_model, args.checkpoint, args.calibration)
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())

