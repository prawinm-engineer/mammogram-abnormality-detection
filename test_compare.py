import json
import unittest
from compare import ROOT, metrics


class ReportTests(unittest.TestCase):
    def test_report(self):
        data = json.loads((ROOT / "results.json").read_text())
        for name, correct, malignant in [("CNN", 353, 253), ("VGG16", 367, 198)]:
            c = data[name]
            self.assertEqual(c["tn"] + c["fp"], 295)
            self.assertEqual(c["tp"] + c["fn"], 295)
            self.assertAlmostEqual(metrics(**c)["Accuracy"], correct / 590)
            self.assertAlmostEqual(metrics(**c)["Malignant recall"], malignant / 295)

    def test_invalid_counts(self):
        for row in [(0, 0, 1, 2), (-1, 2, 1, 3)]:
            with self.assertRaises(ValueError):
                metrics(*row)
