import unittest

from src.projection_iterations import initial_projection_iterations


class InitialProjectionIterationsTests(unittest.TestCase):
    def test_unset_first_iteration_limit(self):
        self.assertEqual(initial_projection_iterations(20, None, 0), 400)
        self.assertEqual(initial_projection_iterations(20, None, 1), 200)

    def test_configured_limit_is_preserved(self):
        self.assertEqual(initial_projection_iterations(20, 50, 0), 50)
        self.assertEqual(initial_projection_iterations(20, 50, 1), 50)
        self.assertEqual(initial_projection_iterations(20, 300, 1), 200)

    def test_explicit_second_factor_budget_only(self):
        self.assertEqual(initial_projection_iterations(100, 3500, 0, 300), 3500)
        self.assertEqual(initial_projection_iterations(100, 3500, 1, 300), 300)
        self.assertEqual(initial_projection_iterations(100, 3500, 2, 300), 1000)
        self.assertEqual(initial_projection_iterations(100, 3500, 1), 1000)


if __name__ == "__main__":
    unittest.main()
