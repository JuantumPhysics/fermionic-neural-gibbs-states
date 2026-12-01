import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from analysis.monitor_thermal_run import measurements, projections, series


class MonitorThermalRunTest(unittest.TestCase):
    def test_complex_and_scalar_series(self):
        self.assertEqual(series({'real': {'value': [1, 2]}}), [1, 2])
        self.assertEqual(series([3, 4]), [3, 4])
        self.assertEqual(series(None), [])

    def test_partial_logs_and_projection_summary(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / 'tevo.log').write_text(json.dumps({
                't': {'value': [0, .1]},
                'ham_t': {'Mean': {'real': {'value': [-1, -2]}},
                          'Sigma': {'value': [.1, .2]}}}))
            inner = root / 'inner_t0.00000_op0.log'
            inner.write_text(json.dumps({
                'Infidelity': {'Mean': [0.1, 0.02], 'Sigma': [0.01, 0.005]},
                'backtrack': {'value': [False, True]}}))
            (root / 'inner_t0.10000_op0.log').write_text('{')
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                measurements(root / 'tevo.log', 'work')
                projections(root)
            report = out.getvalue()
            self.assertIn('work: 2 logged energy measurements', report)
            self.assertIn('inner_t0.00000_op0.log', report)
            self.assertIn('0.02', report)
            self.assertIn('incomplete', report)


if __name__ == '__main__':
    unittest.main()
