from __future__ import annotations

import unittest

import jax.numpy as jnp

from stl.formula import Always, Identity


class FormulaTests(unittest.TestCase):
    def test_always_with_infinite_interval_evaluates_without_missing_helpers(self) -> None:
        formula = Always(Identity(), interval=[0, jnp.inf])

        result = formula.robustness_trace(jnp.array([1.0, 2.0], dtype=jnp.float32))

        self.assertEqual(result.shape, (2,))
        self.assertTrue(
            jnp.allclose(result, jnp.array([1.0, -1.0e9], dtype=jnp.float32))
        )


if __name__ == "__main__":
    unittest.main()
