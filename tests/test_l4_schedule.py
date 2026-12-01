import unittest
import ast
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import optax
from src.l4_schedule import fig1c_diagonal_shift, fig1c_learning_rate, fig1a_projection_iterations, validate_l4_schedule, validate_l4_second_iterations, work_learning_rate, selected_shift, l4_warmup_cycles, later_projection_iterations


class TestL4Schedule(unittest.TestCase):
    def test_candidate_historical_warmup_cycles(self):
        self.assertEqual(l4_warmup_cycles(0, 0), 10)
        self.assertEqual(l4_warmup_cycles(0, 1), 4)
        self.assertEqual(l4_warmup_cycles(.005, 0), 4)
        self.assertEqual(l4_warmup_cycles(0, 0, True), 4)

    def test_default_work_schedule_exactly_matches_inherited(self):
        for n in (20,125,1500):
            expected=optax.schedules.cosine_onecycle_schedule(n,.03/4,pct_start=.5,div_factor=10,final_div_factor=.1)
            actual=work_learning_rate(False,.03,n,0.,0)
            for step in (0,1,n//2,n-1):
                np.testing.assert_array_equal(actual(step),expected(step))
        self.assertEqual(work_learning_rate(False,.03,20,0.,1),.03)
        self.assertEqual(work_learning_rate(False,.03,20,.005,0),.03)

    def test_fig1a_shift_threshold_and_default(self):
        source = (Path(__file__).resolve().parents[1] / 'finiteT-main.py').read_text()
        tree = ast.parse(source)
        fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)
                  and n.name == 'get_diag_shift_schedule')
        module = ast.fix_missing_locations(ast.Module(body=[fn], type_ignores=[]))
        cfg = SimpleNamespace(l4_fig1c_first_pct=None, l4_fig1a_schedule=True,
                              imp_sampling=False, diag_shift=1e-6)
        scope = {'np': np, 'optax': optax, 'th_cfg': cfg, 'Vt': 1., 'printr': lambda *a, **k: None}
        exec(compile(module, '<schedule>', 'exec'), scope)
        schedule = scope['get_diag_shift_schedule']
        l4 = schedule(.25, 150)
        expected_l4 = optax.schedules.exponential_decay(
            .01, 15, .0001, transition_begin=15, end_value=1e-6)
        for step in (0, 20, 75, 149):
            np.testing.assert_array_equal(l4(step), expected_l4(step))
        late = schedule(1.5, 150)
        self.assertAlmostEqual(float(late(149)), 1e-6, delta=2e-7)
        cfg.l4_fig1a_schedule = False
        default = schedule(.25, 150)
        expected_default = optax.schedules.exponential_decay(
            .01, 75, .0001, transition_begin=15, end_value=1e-6)
        for step in (0, 20, 75, 149):
            np.testing.assert_array_equal(default(step), expected_default(step))

    def test_fig1c_recorded_schedules(self):
        for pct in (.3, .4):
            actual = fig1c_learning_rate(.04, 150, 0., 0, pct)
            expected = optax.schedules.cosine_onecycle_schedule(
                150, .04, pct_start=pct, div_factor=10, final_div_factor=.1)
            for step in (0, 20, 75, 149):
                np.testing.assert_array_equal(actual(step), expected(step))
        for beta, start, begin, end, final in ((0., .1, 15, 45, 1e-6),
                (.25, .01, 15, 30, 1e-6), (.75, .01, 45, 75, 1e-6),
                (1.5, .01, 45, 75, 1e-4)):
            actual = fig1c_diagonal_shift(beta, 150, beta == 0., 4., 1e-6)
            expected = optax.schedules.exponential_decay(
                start, end-begin, final/start, transition_begin=begin, end_value=final)
            for step in (0, 20, 75, 149):
                np.testing.assert_array_equal(actual(step), expected(step))

    def test_fig1a_projection_counts_match_source(self):
        self.assertIsNone(fig1a_projection_iterations(0., 0, 150))
        self.assertEqual(fig1a_projection_iterations(.005, 1, 150), 150)
        self.assertEqual(fig1a_projection_iterations(.125, 0, 150), 450)

    def test_fig1a_later_onecycle_matches_recorded_source(self):
        n, lr = 150, .025
        expected = optax.schedules.cosine_onecycle_schedule(
            n, lr, pct_start=.8, div_factor=1, final_div_factor=10)
        actual = work_learning_rate(False, lr, n, .005, 0, True)
        for step in (0, 1, 75, 149):
            np.testing.assert_array_equal(actual(step), expected(step))

    def test_opt_in_constant_work_and_unmodified_cooling(self):
        for t,projection in ((0.,0),(0.,1),(.2,5)):
            self.assertEqual(work_learning_rate(True,.03,20,t,projection),.03)
        original=lambda n:.01/(n+1)
        self.assertIs(selected_shift(False,True,1e-4,original),original)
        self.assertIs(selected_shift(False,False,1e-4,original),original)
        self.assertIs(selected_shift(True,False,1e-4,original),original)
        self.assertEqual(selected_shift(True,True,1e-4,original),1e-4)
        self.assertEqual(selected_shift(True,False,1e-4,original,True),1e-4)
        self.assertIs(selected_shift(False,True,1e-4,original,True),original)

    def test_recorded_later_work_and_cooling_counts(self):
        for t in (.005, .5, .55):
            self.assertEqual(later_projection_iterations(True,t,100),100)
            self.assertIsNone(later_projection_iterations(False,t,100))
        self.assertIsNone(later_projection_iterations(True,0.,100))
        self.assertEqual(later_projection_iterations(True,0.,100,False),100)
        self.assertIsNone(later_projection_iterations(False,0.,100,False))

    def test_opt_in_rejects_l8_spinful_and_other_dynamics(self):
        validate_l4_schedule(True,4,4,True,True,False)
        for case in ((8,8,True,True,False),(4,4,False,True,False),(4,4,True,False,False),(4,4,True,True,True)):
            with self.assertRaises(ValueError):validate_l4_schedule(True,*case)
        # Default is legal for all existing configurations.
        validate_l4_schedule(False,8,8,False,True,False)

    def test_second_factor_budget_scope(self):
        validate_l4_second_iterations(300,4,4,True,True,False,False,2)
        for value in (0,-1,True,1.5):
            with self.subTest(value=value), self.assertRaises(ValueError):
                validate_l4_second_iterations(value,4,4,True,True,False,False,2)
        for case in ((8,8,True,True,False,False,2), (4,4,False,True,False,False,2),
                     (4,4,True,False,False,False,2), (4,4,True,True,True,False,2),
                     (4,4,True,True,False,True,2), (4,4,True,True,False,False,3)):
            with self.subTest(case=case), self.assertRaises(ValueError):
                validate_l4_second_iterations(300,*case)
            validate_l4_second_iterations(None,*case)


if __name__=='__main__':unittest.main()
