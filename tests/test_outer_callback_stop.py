"""Exercise QDynamics.run callback control without evolving or sampling a state."""
import unittest
from unittest.mock import patch

from fidelity.src.driver import qdynamics


class FakeState:
    n_samples = 10


class FakeDriver:
    def __init__(self):
        self.t = 0.0
        self.step_count = 0
        self.step_value = 0
        self.state = FakeState()
        self._n_samples_obs = None
        self._postfix = {}
        self._loss_name = 'loss'
        self._loss_stats = None
        self.visited = []
        self.checkpoints = 0

    def _iter(self, *args, **kwargs):
        for step in range(3):
            self.t = self.step_count = self.step_value = step
            self.visited.append(step)
            yield step

    def estimate(self, obs):
        return {'value': self.step_count}

    def _log_additional_data(self, *args):
        pass

    def _maybe_save_unique_checkpoint(self):
        self.checkpoints += 1


class FakeLogger:
    def __init__(self):
        self.records = []
        self.flushed = False

    def __call__(self, step, data, state):
        self.records.append((step, dict(data)))

    def flush(self, state):
        self.flushed = True


class FakeProgress:
    def __init__(self, **kwargs):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def unpause(self):
        pass

    def set_postfix(self, *args):
        pass

    def refresh(self):
        pass


class OuterCallbackStopTests(unittest.TestCase):
    def run_driver(self, callback, mpi_result=None):
        driver, logger = FakeDriver(), FakeLogger()
        with patch.object(qdynamics, 'DynamicsCheckpointer', return_value=lambda _: None), \
             patch.object(qdynamics, 'tqdm', FakeProgress), \
             patch.object(qdynamics.jax, 'effects_barrier'), \
             patch.object(qdynamics.jax, 'process_index', return_value=0), \
             patch.object(qdynamics.mpi, 'mpi_any', side_effect=mpi_result or (lambda x: x)) as collective:
            qdynamics.QDynamics.run(driver, T=3, out=logger, callback=callback,
                                    show_progress=False)
        self.assertTrue(logger.flushed)
        return driver, logger, [call.args[0] for call in collective.call_args_list]

    def test_stop_is_honoured_after_all_callbacks_and_logging(self):
        calls = []
        def stop(step, data, driver):
            calls.append(('stop', step))
            data['marked'] = True
            return step != 1
        def other(step, data, driver):
            calls.append(('other', step))
            return True
        driver, logger, flags = self.run_driver([stop, other])
        self.assertEqual(driver.visited, [0, 1])
        self.assertEqual(calls, [('stop', 0), ('other', 0), ('stop', 1), ('other', 1)])
        self.assertEqual(flags, [False, True])
        self.assertEqual([row[0] for row in logger.records], [0, 1])
        self.assertTrue(logger.records[-1][1]['marked'])
        self.assertEqual(driver.checkpoints, 2)

    def test_always_true_callbacks_retain_full_sequence(self):
        driver, logger, flags = self.run_driver(lambda *_: True)
        self.assertEqual(driver.visited, [0, 1, 2])
        self.assertEqual(flags, [False, False, False])
        self.assertEqual([row[0] for row in logger.records], [0, 1, 2])

    def test_remote_stop_is_honoured(self):
        outcomes = iter([False, True])
        driver, _, flags = self.run_driver(lambda *_: True, lambda _: next(outcomes))
        self.assertEqual(driver.visited, [0, 1])
        self.assertEqual(flags, [False, False])


if __name__ == '__main__':
    unittest.main()
