import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np
import torch

from src.augment import augment, dilate_scratch, warp
from src.dataset import Pairs, read_gray, splits
from src.infer import Inspector, load_checkpoint, validate_calibration
from src.inspection import Inspection
from src.losses import BCEDice
from src.serial_controller import Arduino


class TechnicalChecks(unittest.TestCase):
    def test_geometry_is_aligned_and_deterministic(self):
        # Matrices de coeficientes para comprobar la geometría y no fotografías.
        masks = np.zeros((3, 20, 20), np.float32)
        masks[:, 7:11, 7:11] = 1
        matrices = masks[:2].copy()
        moved, target = warp(matrices, masks, np.array([[1, 0, 2], [0, 1, 3]], dtype=float))
        np.testing.assert_array_equal(moved, target[:2])
        self.assertEqual(target[0, 10, 9], 1)
        for a, b in zip(augment(matrices, masks, "full", np.random.default_rng(42)),
                        augment(matrices, masks, "full", np.random.default_rng(42))):
            np.testing.assert_array_equal(a, b)
        a, b = augment(matrices, masks, "none", np.random.default_rng(1))
        self.assertIs(a, matrices)
        self.assertIs(b, masks)
        self.assertEqual(moved.shape, matrices.shape)

    def test_scratch_only(self):
        masks = np.zeros((3, 11, 11), dtype=bool)
        masks[:, 3:8, 5] = True
        for size in (3, 5):
            expanded = dilate_scratch(masks, size)
            np.testing.assert_array_equal(expanded[:2], masks[:2])
            self.assertEqual(expanded[2, 5].sum(), size)
            self.assertEqual(masks[2, 5].sum(), 1)

    def test_empty_small_multilabel_and_finite_gradient(self):
        loss = BCEDice(torch.ones(3), smooth=1e-5)
        for values in ((0, 0, 0), (0, 0, 1), (1, 1, 1)):
            masks = torch.tensor(values, dtype=torch.float32).reshape(1, 3, 1, 1)
            parameter = torch.nn.Parameter(torch.full((1, 3, 1, 1), -18.0))
            before = parameter.detach().clone()
            optimizer = torch.optim.SGD([parameter], lr=1)
            value = loss(parameter, masks)
            value.backward()
            self.assertTrue(torch.isfinite(value))
            self.assertTrue(torch.isfinite(parameter.grad).all())
            optimizer.step()
            self.assertFalse(torch.equal(before, parameter))

    def test_split_leak_and_corrupt_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            partition = root / "splits.json"
            partition.write_text(json.dumps(dict(train=["A"], val=["a"], test=["B"])))
            with self.assertWarnsRegex(UserWarning, "6/2/2"):
                with self.assertRaisesRegex(ValueError, "Pieza repetida"):
                    splits(partition)
            with self.assertRaisesRegex(ValueError, "ausentes"):
                Pairs(root, ["A"])
            broken = root / "corrupt.png"
            broken.write_bytes(b"damaged")
            with self.assertRaisesRegex(ValueError, "PNG"):
                read_gray(broken)
            with self.assertRaisesRegex(ValueError, "leer"):
                read_gray(root / "missing.png")

    def test_sanity_metadata_and_calibration(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "metadata.pt"
            torch.save({"sanity": True, "epoch": 1}, path)
            with self.assertRaisesRegex(ValueError, "entrenamiento principal"):
                load_checkpoint(path)
        data = {"checkpoint_sha256": "expected", "thresholds": [0.2, 0.3, 0.4], "areas": [1, 3, 5]}
        self.assertEqual(validate_calibration(data, "expected"), (data["thresholds"], data["areas"]))
        with self.assertRaisesRegex(ValueError, "Calibración"):
            validate_calibration(data, "other")

    def test_coverage_and_guarded_serial(self):
        inspection = Inspection("P", frozenset({"A", "B"}), "model", "cal")
        arduino = Arduino.__new__(Arduino)
        arduino._send = Mock()
        arduino.status = Mock(return_value=("OFF", "REVISION"))
        with self.assertRaises(ValueError):
            arduino.send("ACEPTAR")
        self.assertEqual(arduino.signal(inspection), "REVISION")
        def result(view, detected, valid=True):
            return SimpleNamespace(piece="P", view=view, checkpoint_sha256="model",
                                   calibration_sha256="cal", capture_valid=valid, detected=detected)
        inspection.record(result("A", False))
        with self.assertRaises(ValueError):
            inspection.record(result("B", False, False))
        self.assertEqual(arduino.signal(inspection), "REVISION")
        inspection.record(result("B", True))
        arduino.status.side_effect = [("OFF", "REVISION"), ("OFF", "RECHAZAR")]
        self.assertEqual(arduino.signal(inspection), "RECHAZAR")
        inspection.record(result("B", False))
        arduino.status.side_effect = [("OFF", "REVISION"), ("OFF", "ACEPTAR")]
        self.assertEqual(arduino.signal(inspection), "ACEPTAR")
        arduino.status.side_effect = [("OFF", "REVISION"), ("OFF", "ERROR")]
        with self.assertRaises(OSError):
            arduino.signal(inspection)
        arduino.status.side_effect = None
        arduino.status.return_value = ("RASANTE", "REVISION")
        with self.assertRaises(OSError):
            arduino.signal(inspection)
        arduino._send.assert_called_with("ERROR")

    def test_presentation_uses_diagnostic_commands_and_turns_off(self):
        arduino = Arduino.__new__(Arduino)
        arduino.connection = Mock(is_open=True)
        arduino.send = Mock()
        arduino.status = Mock(side_effect=[("OFF", "DIAG_ROJO"), ("OFF", "DIAG_VERDE"),
                                           ("OFF", "REVISION")])
        cancelled = Mock()
        cancelled.is_set.return_value = False
        cancelled.wait.return_value = False
        self.assertTrue(arduino.demonstrate_leds(cancelled))
        self.assertEqual([call.args[0] for call in arduino.send.call_args_list],
                         ["APAGAR_LUCES", "DIAG_ROJO", "DIAG_VERDE", "REVISION"])

    def test_presentation_failure_still_requests_shutdown(self):
        arduino = Arduino.__new__(Arduino)
        arduino.connection = Mock(is_open=True)
        arduino.send = Mock()
        arduino.status = Mock(return_value=("OFF", "REVISION"))
        cancelled = Mock()
        cancelled.is_set.return_value = False
        with self.assertRaisesRegex(OSError, "DIAG_ROJO"):
            arduino.demonstrate_leds(cancelled)
        self.assertEqual([call.args[0] for call in arduino.send.call_args_list],
                         ["APAGAR_LUCES", "DIAG_ROJO", "REVISION"])

    def test_serial_correlates_response_and_closes_on_failure(self):
        arduino = Arduino.__new__(Arduino)
        arduino.connection = Mock(port="TECNICO")
        def reply(*args, **kwargs):
            token = arduino.connection.write.call_args.args[0].split()[0]
            return b"OK " + token + b" OFF REVISION\n"
        arduino.connection.read_until.side_effect = reply
        self.assertEqual(arduino.status(), ("OFF", "REVISION"))
        arduino.connection.read_until.side_effect = OSError("Puerto desconectado")
        with self.assertLogs("src.serial_controller", level="ERROR"):
            with self.assertRaises(OSError):
                arduino.send("PING")
        arduino.connection.close.assert_called_once()


@unittest.skipUnless(os.environ.get("QC_REAL_ROOT"), "Requiere QC_REAL_ROOT y una partición con fotos y máscaras reales")
class RealDatasetChecks(unittest.TestCase):
    def test_real_pairs_and_masks(self):
        root = Path(os.environ["QC_REAL_ROOT"])
        for pieces in splits(root / "splits.json").values():
            pairs = Pairs(root, pieces)
            for index in range(len(pairs)):
                photos, masks = pairs.raw(index)
                self.assertEqual(photos.shape[0], 2)
                self.assertEqual(masks.shape, (3, *photos.shape[-2:]))


@unittest.skipUnless(all(os.environ.get(key) for key in ("QC_REAL_ROOT", "QC_CHECKPOINT", "QC_CALIBRATION")),
                     "Requiere datos reales, checkpoint entrenado y calibración")
class RealInferenceChecks(unittest.TestCase):
    def test_real_inference_writes_outputs(self):
        root = Path(os.environ["QC_REAL_ROOT"])
        pairs = Pairs(root, splits(root / "splits.json")["val"])
        piece, view = pairs.views[0]
        model = Inspector(Path(os.environ["QC_CHECKPOINT"]), Path(os.environ["QC_CALIBRATION"]), "cpu")
        with tempfile.TemporaryDirectory() as tmp:
            result = model.inspect(pairs.photo_paths(0), piece, view, Path(tmp) / "result")
            self.assertFalse(result.capture_valid)
            for name in ("rebaba.png", "chatter.png", "rayadura.png", "resultado.json"):
                self.assertTrue((result.output / name).is_file())

