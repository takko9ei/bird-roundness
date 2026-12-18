"""Unit tests for controller.upload_limits (stdlib only, no heavy deps)."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from controller.upload_limits import (  # noqa: E402
    MAX_FILES,
    MAX_FILE_BYTES,
    MAX_TOTAL_BYTES,
    UploadTooLarge,
    check_file_count,
    check_file_size,
    check_total_size,
)


class UploadLimitsTest(unittest.TestCase):
    def test_count_at_limit_ok(self):
        check_file_count(MAX_FILES)

    def test_count_over_limit_rejected(self):
        with self.assertRaises(UploadTooLarge):
            check_file_count(MAX_FILES + 1)

    def test_file_size_at_limit_ok(self):
        check_file_size("bird.jpg", MAX_FILE_BYTES)

    def test_file_size_over_limit_rejected(self):
        with self.assertRaises(UploadTooLarge):
            check_file_size("bird.jpg", MAX_FILE_BYTES + 1)

    def test_total_size_at_limit_ok(self):
        check_total_size(MAX_TOTAL_BYTES)

    def test_total_size_over_limit_rejected(self):
        with self.assertRaises(UploadTooLarge):
            check_total_size(MAX_TOTAL_BYTES + 1)


if __name__ == "__main__":
    unittest.main()
