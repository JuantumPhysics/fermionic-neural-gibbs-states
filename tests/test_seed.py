import unittest

from fidelity.src.seed import derive_seed, state_seed_kwargs


class NamedSeedsTest(unittest.TestCase):
    def test_unseeded_path_passes_no_constructor_overrides(self):
        self.assertIsNone(derive_seed(None, "anything"))
        self.assertEqual(state_seed_kwargs(None, "state", sampled=True), {})
        self.assertEqual(state_seed_kwargs(None, "state", sampled=False), {})

    def test_names_are_stable_and_separate_parameter_and_sampler_streams(self):
        stream = state_seed_kwargs(123, "main", sampled=True)
        self.assertEqual(stream, state_seed_kwargs(123, "main", sampled=True))
        self.assertNotEqual(stream["seed"], stream["sampler_seed"])
        self.assertNotEqual(stream["seed"], derive_seed(124, "main/parameters"))
        self.assertNotEqual(stream["seed"], derive_seed(123, "other/parameters"))
        self.assertEqual(state_seed_kwargs(123, "main", sampled=False), {"seed": stream["seed"]})
        self.assertTrue(all(0 <= value < 2**32 for value in stream.values()))

    def test_invalid_seed_rejected(self):
        for value in (-1, 2**32, 2.5, True):
            with self.subTest(seed=value), self.assertRaises(ValueError):
                derive_seed(value, "main")


if __name__ == "__main__":
    unittest.main()
