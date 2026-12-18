import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest


class DashboardTests(unittest.TestCase):
    def test_minimum_iterations_and_cached_results(self):
        path = Path(__file__).resolve().parents[1] / "app.py"
        app = AppTest.from_file(str(path), default_timeout=120).run()
        self.assertFalse(app.exception)
        app.slider[4].set_value(50)
        snapshots = []
        for nodes in (100, 150, 100):
            app.slider[0].set_value(nodes)
            app.button[0].click().run()
            self.assertFalse(app.exception)
            self.assertEqual(app.metric[0].value, str(nodes))
            # Older Streamlit test runners expose the image list as "imgs".
            images = app.get("image") or app.get("imgs")
            self.assertEqual(len(images), 5)
            urls = [item.proto.imgs[0].url for item in images]
            self.assertEqual(len(set(urls)), 5)
            snapshots.append((urls, [metric.value for metric in app.metric]))
        self.assertNotEqual(snapshots[0][0], snapshots[1][0])
        self.assertEqual(snapshots[0], snapshots[2])
