"""Unit tests for service.config (stdlib only, no heavy deps)."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from service.config import DEFAULT_CORE_FRACTION, parse_core_fraction  # noqa: E402


class ParseCoreFractionTest(unittest.TestCase):
    def test_unset_or_blank_uses_default(self):
        self.assertEqual(parse_core_fraction(None), DEFAULT_CORE_FRACTION)
        self.assertEqual(parse_core_fraction("  "), DEFAULT_CORE_FRACTION)

    def test_valid_values(self):
        self.assertEqual(parse_core_fraction("0.25"), 0.25)
        self.assertEqual(parse_core_fraction("1"), 1.0)

    def test_non_numeric_rejected(self):
        with self.assertRaises(ValueError):
            parse_core_fraction("abc")

    def test_out_of_range_rejected(self):
        for raw in ("0", "-0.5", "1.5", "nan", "inf"):
            with self.assertRaises(ValueError, msg=raw):
                parse_core_fraction(raw)


if __name__ == "__main__":
    unittest.main()
