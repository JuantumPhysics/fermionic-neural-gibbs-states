"""Check the opt-in selection clears cached samples and rejects missing state."""
import unittest
from src.initialization_selection import restore_best_initialization, restore_last_accepted_initialization, select_initialization_optimizer


class State:
    def __init__(self):
        self.variables = {'params': {'x': 2}}
        self.resets = 0

    def reset(self):
        self.resets += 1


class InitializationSelectionTest(unittest.TestCase):
    def test_optimizer_choice_preserves_historical_default(self):
        inherited, scheduled = object(), object()
        self.assertIs(select_initialization_optimizer('legacy', inherited, scheduled), inherited)
        self.assertIs(select_initialization_optimizer('scheduled_sgd', inherited, scheduled), scheduled)
        with self.assertRaises(ValueError):
            select_initialization_optimizer('unknown', inherited, scheduled)

    def test_restore_and_reset(self):
        state = State()
        best = {'params': {'x': 1}}
        restore_best_initialization(state, best)
        self.assertEqual(state.variables, best)
        self.assertEqual(state.resets, 1)

    def test_missing_best_does_not_touch_state(self):
        state = State()
        with self.assertRaises(ValueError):
            restore_best_initialization(state, None)
        self.assertEqual(state.variables, {'params': {'x': 2}})
        self.assertEqual(state.resets, 0)

    def test_last_accepted_restores_finite_checkpoint(self):
        from types import SimpleNamespace
        state = State()
        checkpoint = SimpleNamespace(variables={'params': {'x': 1}}, loss_stats=SimpleNamespace(mean=.1))
        restore_last_accepted_initialization(state, SimpleNamespace(_checkpoint=checkpoint))
        self.assertEqual(state.variables['params']['x'], 1)
        self.assertEqual(state.resets, 1)
        checkpoint.loss_stats.mean = float('nan')
        with self.assertRaises(ValueError):
            restore_last_accepted_initialization(state, SimpleNamespace(_checkpoint=checkpoint))


if __name__ == '__main__':
    unittest.main()
