import ast
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]


class StaticChecks(unittest.TestCase):
    def test_source_compiles(self):
        modules = list((ROOT / "src").glob("*.py"))
        self.assertGreaterEqual(len(modules), 9)
        for path in modules:
            with self.subTest(path=path.name):
                compile(path.read_text(encoding="utf-8"), str(path), "exec")

    def test_arduino_command_contract(self):
        source = (ROOT / "src/serial_controller.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        assignment = next(n for n in tree.body if isinstance(n, ast.Assign)
                          and any(isinstance(t, ast.Name) and t.id == "COMMANDS" for t in n.targets))
        commands = ast.literal_eval(assignment.value.args[0])
        firmware = (ROOT / "arduino/control_calidad/control_calidad.ino").read_text(encoding="utf-8")
        self.assertTrue({"DIAG_ROJO", "DIAG_VERDE", "REVISION"} <= commands)
        for command in commands:
            self.assertIn(f'"{command}"', firmware)
        self.assertTrue({"ACEPTAR", "RECHAZAR", "ERROR"} <= commands)
        self.assertIn("safeError();", firmware)
        self.assertIn("WATCHDOG_MS", firmware)

