from __future__ import annotations

import unittest

from stl.monitor import STLDistanceMonitor


class RulesYamlTests(unittest.TestCase):
    def test_stl_rules_yaml_uses_real_yaml_and_loads(self) -> None:
        monitor = STLDistanceMonitor(threshold_m=100.0, window_steps=2)

        self.assertGreater(len(monitor.compiled_rules), 0)
        self.assertEqual(monitor.compiled_rules[0].name, "origin_to_drone1")
        self.assertEqual(monitor.compiled_rules[0].op, ">")


if __name__ == "__main__":
    unittest.main()
