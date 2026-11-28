import logging
from time import monotonic, sleep
from uuid import uuid4

import serial

from .inspection import Inspection

LOG = logging.getLogger(__name__)
COMMANDS = frozenset({"PING", "ESTADO", "LUZ_DIFUSA", "LUZ_RASANTE", "APAGAR_LUCES",
                      "REVISION", "AVISO_REVISION", "ERROR", "ACEPTAR", "RECHAZAR", "DIAG_ROJO", "DIAG_VERDE"})


class Arduino:
    def __init__(self, port, baud=115200):
        self.connection = serial.Serial(port, baud, timeout=0.15, write_timeout=1)
        try:
            sleep(2)
            self.connection.reset_input_buffer()
            for command in ("PING", "APAGAR_LUCES", "REVISION"):
                self.send(command)
            self.status()
        except Exception:
            self.connection.close()
            raise
        LOG.info("Arduino confirmado en %s", port)

    @property
    def connected(self):
        return self.connection.is_open

    def send(self, command):
        if command in ("ACEPTAR", "RECHAZAR"):
            raise ValueError("La orden requiere una inspección completa")
        return self._send(command)

    def signal(self, inspection):
        if not isinstance(inspection, Inspection):
            raise ValueError('La decisión requiere una inspección de pieza')
        command = inspection.decision
        if command not in ("REVISION", "ACEPTAR", "RECHAZAR"):
            raise ValueError("Resultado de inspección inválido")
        if command != "REVISION" and self.status()[0] != "OFF":
            self.send("ERROR")
            raise OSError("Las luces deben estar apagadas antes de señalizar")
        self._send(command)
        if command != 'REVISION' and self.status() != ('OFF', command):
            self.send('ERROR')
            raise OSError('Arduino no confirmó el estado de los indicadores')
        return command

    def review_warning(self):
        self.send("AVISO_REVISION")
        status = self.status()
        if status != ("OFF", "AVISO_REVISION"):
            self.send("ERROR")
            raise OSError("Arduino no confirmó el aviso de revisión")
        return status

    def demonstrate_leds(self, cancelled):
        """Prueba física independiente de cualquier resultado de inspección."""
        self.send("APAGAR_LUCES")
        try:
            for command in ("DIAG_ROJO", "DIAG_VERDE"):
                if cancelled.is_set():
                    return False
                self.send(command)
                if self.status() != ("OFF", command):
                    raise OSError(f"Arduino no confirmó el pulso {command}")
                LOG.info("Pulso de demostración confirmado: %s", command)
                if cancelled.wait(1.05):
                    return False
            return True
        finally:
            if self.connected:
                self.send("REVISION")
                if self.status() != ("OFF", "REVISION"):
                    self.send("ERROR")
                    raise OSError("Arduino no confirmó el apagado de los indicadores")

    def status(self):
        values = self.send("ESTADO").split()
        if (len(values) != 2 or values[0] not in ("OFF", "DIFUSA", "RASANTE")
                or values[1] not in ("REVISION", "AVISO_REVISION", "ERROR", "ACEPTAR", "RECHAZAR",
                                     "DIAG_VERDE", "DIAG_ROJO")):
            self.connection.close()
            raise OSError("Estado inválido del Arduino")
        return tuple(values)

    def _send(self, command):
        if command not in COMMANDS:
            raise ValueError(f"Orden no habilitada: {command}")
        token = uuid4().hex[:12]
        try:
            self.connection.write(f"{token} {command}\n".encode("ascii"))
            deadline = monotonic() + 1.5
            buffer = bytearray()
            while monotonic() < deadline:
                buffer.extend(self.connection.read_until(b"\n", size=96))
                if not buffer.endswith(b"\n"):
                    if len(buffer) > 96:
                        buffer.clear()
                    continue
                response = bytes(buffer).decode("ascii", errors="replace").strip().split()
                buffer.clear()
                if response[:2] == ["OK", token]:
                    return " ".join(response[2:])
                if response[:2] == ["ERROR", token]:
                    raise OSError(f"Arduino rechazó {command}")
            raise TimeoutError(f"Sin confirmación de Arduino para {command}")
        except OSError:
            LOG.exception("Fallo serial en %s al enviar %s", self.connection.port, command)
            self.connection.close()
            raise

    def close(self):
        if self.connected:
            try:
                self.send("REVISION")
                self.send("APAGAR_LUCES")
            finally:
                self.connection.close()
                LOG.info("Arduino desconectado")

