"""Selection checks without Monte Carlo sampling or a dynamics run."""
import unittest
from types import SimpleNamespace

from fidelity.src.utils import TrackBestModel


class TestTrackBestModel(unittest.TestCase):
    def test_absolute_selection_can_improve_after_negative_loss(self):
        tracker = TrackBestModel(absolute_value=True)
        driver = SimpleNamespace(_loss_name='loss', state=SimpleNamespace(variables={'p': 1}))
        first = SimpleNamespace(mean=-0.2, error_of_mean=0.01)
        tracker(1, {'loss': first}, driver)
        driver.state.variables = {'p': 2}
        better = SimpleNamespace(mean=0.1, error_of_mean=0.01)
        tracker(2, {'loss': better}, driver)
        driver.state.variables = {'p': 3}
        tracker(3, {'loss': SimpleNamespace(mean=-0.3, error_of_mean=0.01)}, driver)
        step, stats, variables = tracker.get_best_step()
        self.assertEqual(step, 2)
        self.assertIs(stats, better)
        self.assertEqual(variables['p'], 2)
        self.assertEqual(tracker.best_loss_value, 0.1)

    def test_signed_mode_and_upper_bound_keep_their_comparison(self):
        driver = SimpleNamespace(_loss_name='loss', state=SimpleNamespace(variables={'p': 1}))
        signed = TrackBestModel(absolute_value=False)
        signed(0, {'loss': SimpleNamespace(mean=-0.2, error_of_mean=0.01)}, driver)
        signed(1, {'loss': SimpleNamespace(mean=0.1, error_of_mean=0.01)}, driver)
        self.assertEqual(signed.get_best_step()[0], 0)
        upper = TrackBestModel(absolute_value=True, upper_value=True)
        upper(0, {'loss': SimpleNamespace(mean=-0.2, error_of_mean=0.01)}, driver)
        upper(1, {'loss': SimpleNamespace(mean=0.1, error_of_mean=0.02)}, driver)
        self.assertEqual(upper.get_best_step()[0], 1)

    def test_upper_bound_handles_a_previous_missing_uncertainty(self):
        driver = SimpleNamespace(_loss_name='loss', state=SimpleNamespace(variables={'p': 1}))
        tracker = TrackBestModel(upper_value=True, absolute_value=True)
        tracker(0, {'loss': SimpleNamespace(mean=0.2, error_of_mean=None)}, driver)
        tracker(1, {'loss': SimpleNamespace(mean=0.1, error_of_mean=0.01)}, driver)
        self.assertEqual(tracker.get_best_step()[0], 1)


if __name__ == '__main__':
    unittest.main()
