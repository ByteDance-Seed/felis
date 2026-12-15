# Copyright (c) 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: CC-BY-NC-4.0

"""CPU-only ABI/binding contract for timing-enabled RMC result diagnostics."""
import math
import unittest


TIMING_FIELDS = (
    "totalWallSeconds", "parentSyncSeconds", "stateDownloadSeconds",
    "stateUploadSeconds", "energyPreparationSeconds", "kernelWallSeconds",
    "shadowInnerWallSeconds", "parentCommitSeconds",
)


class ExchangeTimingBindings(unittest.TestCase):
    def test_default_zero_and_double_roundtrip(self):
        try:
            from RelocationMCPlugin import ExchangeResult
        except ImportError as exc:
            self.skipTest("Built RelocationMCPlugin bindings required: " + str(exc))
        result = ExchangeResult()
        for field in TIMING_FIELDS:
            with self.subTest(field=field):
                self.assertEqual(getattr(result, field), 0.0)
                setattr(result, field, 0.00123456789)
                self.assertEqual(getattr(result, field), 0.00123456789)
                self.assertTrue(math.isfinite(getattr(result, field)))


if __name__ == "__main__":
    unittest.main(verbosity=2)
