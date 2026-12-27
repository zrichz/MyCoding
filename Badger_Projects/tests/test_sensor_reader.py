import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch


SCRIPT = Path(__file__).resolve().parents[1] / "Sensor_reader" / "__init__.py"


class Finished(Exception):
    pass


class FakeScreen:
    width = 296
    height = 128

    def __init__(self):
        self.frames = []
        self.clear()

    def clear(self):
        self.texts = []
        self.shapes = []

    def measure_text(self, text):
        return (len(text) * 6, 8)

    def text(self, text, x, y):
        self.texts.append((text, x, y))

    def rectangle(self, x, y, width, height):
        self.shapes.append(("point", x, y, width, height))

    def line(self, x1, y1, x2, y2):
        self.shapes.append(("line", x1, y1, x2, y2))


def run_reader(cycles):
    screen = FakeScreen()
    state = {"reading": -1}

    class BME:
        def __init__(self, i2c):
            pass

        def read(self):
            state["reading"] += 1
            value = state["reading"]
            return value, 100000 + value * 100, value + 20

    class Light:
        LUX = 0
        PROXIMITY = 1

        def __init__(self, i2c):
            pass

        def get_reading(self):
            value = state["reading"]
            return None if value in (0, 25) else (value, 42)

    def sleep(seconds):
        if seconds == 10 and state["reading"] == cycles - 1:
            raise Finished

    def update():
        screen.frames.append((screen.texts[:], screen.shapes[:]))

    modules = {
        "time": types.SimpleNamespace(sleep=sleep),
        "machine": types.SimpleNamespace(I2C=lambda: object()),
        "breakout_bme280": types.SimpleNamespace(BreakoutBME280=BME),
        "breakout_ltr559": types.SimpleNamespace(BreakoutLTR559=Light),
    }
    namespace = {
        "screen": screen,
        "font": types.SimpleNamespace(nope=object()),
        "badge": types.SimpleNamespace(mode=lambda mode: None, update=update),
        "color": types.SimpleNamespace(white=0, black=1),
        "FULL_UPDATE": 1,
    }
    with patch.dict(sys.modules, modules):
        with open(SCRIPT, encoding="utf-8") as source:
            code = compile(source.read(), str(SCRIPT), "exec")
        try:
            exec(code, namespace)
        except Finished:
            pass
    return namespace, screen


class SensorReaderTests(unittest.TestCase):
    def test_histories_are_bounded_and_missing_light_is_not_recorded(self):
        namespace, screen = run_reader(55)

        self.assertEqual(namespace["temperature_history"], list(range(5, 55)))
        self.assertEqual(namespace["humidity_history"], list(range(25, 75)))
        self.assertEqual(namespace["pressure_history"], list(range(1005, 1055)))
        self.assertEqual(
            namespace["light_history"],
            [value for value in range(1, 55) if value != 25][-50:],
        )
        self.assertIn("Light: waiting", [text for text, _, _ in screen.frames[25][0]])
        self.assertEqual(len(screen.frames), 55)
        texts, shapes = screen.frames[-1]
        graph_start = 16 + max(screen.measure_text(text)[0] for text, _, _ in texts[1:])
        self.assertEqual(sum(shape[0] == "line" for shape in shapes), 4 * 49)
        self.assertEqual([shape[1] for shape in shapes if shape[0] == "point"],
                         [graph_start] * 4)
        self.assertEqual([shapes[index][3] for index in (49, 99, 149, 199)],
                         [screen.width - 9] * 4)

    def test_sparklines_fit_and_flat_history_has_a_visible_line(self):
        namespace, screen = run_reader(2)
        texts, shapes = screen.frames[-1]
        self.assertEqual(len(texts), 5)
        self.assertFalse(any("Proximity" in text or "HOME" in text for text, _, _ in texts))
        graph_start = 16 + max(screen.measure_text(text)[0] for text, _, _ in texts[1:])
        for kind, x1, y1, x2, y2 in shapes:
            self.assertGreaterEqual(x1, graph_start)
            self.assertLess(x1, screen.width)
            self.assertGreaterEqual(y1, 0)
            self.assertLess(y1, screen.height)
            if kind == "line":
                self.assertGreaterEqual(x2, graph_start)
                self.assertLess(x2, screen.width)
                self.assertGreaterEqual(y2, 0)
                self.assertLess(y2, screen.height)

        screen.clear()
        namespace["draw_sparkline"]([4, 4], 150, 30, 100, 20)
        self.assertEqual(screen.shapes[1], ("line", 247, 39, 249, 39))


if __name__ == "__main__":
    unittest.main()
