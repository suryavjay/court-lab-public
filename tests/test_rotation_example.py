"""The two pregame scenarios must conserve minutes and possessions."""

import unittest

from examples.rotation import compare


class RotationExampleTests(unittest.TestCase):
    def test_redistributes_the_missing_role(self):
        for scratch in (1, 3):
            with self.subTest(scratch=scratch):
                rows = compare(scratch)
                for quantity, total in (("minutes", 240), ("poss", 100)):
                    before, after = rows[quantity][0], rows[quantity][1]
                    self.assertAlmostEqual(before.sum(), total)
                    self.assertAlmostEqual(after.sum(), total)
                    self.assertGreater(before[f"A{scratch}"], 0)
                    self.assertEqual(after[f"A{scratch}"], 0)
