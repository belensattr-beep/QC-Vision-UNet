from dataclasses import dataclass, field


@dataclass
class Inspection:
    piece: str
    required: frozenset[str]
    checkpoint: str
    calibration: str
    results: dict = field(default_factory=dict)

    def record(self, result):
        if (result.piece != self.piece or result.view not in self.required
                or result.checkpoint_sha256 != self.checkpoint
                or result.calibration_sha256 != self.calibration or not result.capture_valid):
            raise ValueError("La vista no satisface el protocolo de inspección")
        self.results[result.view] = result

    @property
    def decision(self):
        if len(self.required) < 2 or self.results.keys() != self.required:
            return "REVISION"
        return "RECHAZAR" if any(item.detected for item in self.results.values()) else "ACEPTAR"

