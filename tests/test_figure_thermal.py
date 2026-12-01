"""Validate figure recipe mappings and explicit scientific choices without a GPU."""
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

path = Path(__file__).resolve().parents[1] / "examples" / "figure_thermal.py"
spec = importlib.util.spec_from_file_location("figure_thermal", path)
recipe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(recipe)


class FigureRecipes(unittest.TestCase):
    def invoke(self, args):
        with contextlib.redirect_stdout(io.StringIO()) as captured:
            result = recipe.main(args)
        return result, captured.getvalue()

    def test_default_model_is_final(self):
        defaults = recipe.config_defaults()
        for key, value in {"model.name": "lastv3", "model.optimized": True,
                           "model.small_det": True, "model.new_jast": True,
                           "model.n_det": 1, "model.use_bf": True,
                           "model.use_j": True}.items():
            self.assertEqual(defaults[key], value)

    def test_all_saved_configs_can_be_prepared_with_explicit_choices(self):
        for case in recipe.FIGURE_CONFIGS:
            with self.subTest(case=case):
                result, output = self.invoke([case, "--seed", "123", "--model", "final",
                    "--jastrow", "new", "--edge", "on", "--exp-name", "test"])
                self.assertEqual(result, 0)
                self.assertIn("Source configuration:", output)
                self.assertIn("lastv3", output)
                for item in ("model.small_det=true", "model.use_bf=true", "model.use_j=true", "model.new_jast=true", "model.n_det=1", "model.use_vit=true", "model.use_qk=false", "model.transl_inv=false"):
                    self.assertIn(item, output)
                self.assertIn("Dry run only", output)

    def test_final_model_and_overrides_are_visible(self):
        _, output = self.invoke(["1c-u4", "--seed", "123", "--model", "final",
            "--jastrow", "new", "--edge", "on", "--exp-name", "test",
            "--override", "model.n_samples=2048"])
        self.assertIn("model.n_samples=2048", output)
        self.assertIn("model.use_edge_int=true", output)
        self.assertIn("thermal.minsr_method=5", output)
        self.assertIn("thermal.l4_fig1c_first_pct=0.4", output)
        self.assertIn("thermal.save_uchpt_every=10", output)
        self.assertIn("thermal.reestimate_bt=true", output)
        self.assertIn("thermal.resample_y_every=1", output)
        self.assertIn("lastv3", output)

    def test_spinless_fig1a_saved_beta_and_sampler_settings(self):
        for case, beta in (("1a-beta025", 0.25), ("1a-beta05", 0.5)):
            with self.subTest(case=case):
                _, output = self.invoke([case, "--seed", "123", "--model", "final",
                    "--jastrow", "new", "--edge", "on", "--exp-name", "test"])
                self.assertIn("thermal.l4_fig1a_schedule=true", output)
                self.assertIn("spinless=true", output)
                self.assertIn(f"thermal.beta={beta}", output)
                self.assertIn("thermal.imp_sampling=false", output)
                self.assertIn("model.n_per_orb=32", output)
                self.assertIn("model.new_jast=true", output)
                self.assertIn("model.small_det=true", output)

    def test_fig1c_and_fig2_schedule_selection(self):
        for case, pct in (("1c-u1", "0.4"), ("1c-u2", "0.3"), ("1c-u4", "0.4")):
            with self.subTest(case=case):
                _, output = self.invoke([case, "--seed", "123", "--model", "final",
                    "--jastrow", "new", "--edge", "on", "--exp-name", "test"])
                self.assertIn(f"thermal.l4_fig1c_first_pct={pct}", output)
        _, output = self.invoke(["2a-u4-n26", "--seed", "123", "--model", "final",
            "--jastrow", "new", "--edge", "on", "--exp-name", "test"])
        self.assertNotIn("thermal.l4_fig1c_first_pct=0.", output)

    def test_edge_switch_keeps_the_final_model(self):
        _, output = self.invoke(["1c-u4", "--seed", "123", "--edge", "off",
                                 "--exp-name", "edge_off"])
        self.assertIn("model.use_edge_int=false", output)
        self.assertIn("model.small_det=true", output)
        self.assertIn("model.new_jast=true", output)
        self.assertIn("lastv3", output)

    def test_fig1b_final_recipe(self):
        _, output = self.invoke(["1b-v65", "--seed", "123", "--model", "final",
            "--jastrow", "new", "--edge", "on", "--exp-name", "test"])
        for value in ("spinless=true", "n_per_spin=7", "thermal.Vt=6.5",
                      "model.n_samples=4096", "thermal.n_iters=100",
                      "thermal.n_iters_first=2500", "thermal.diag_shift=0.0001",
                      "thermal.minsr_method=5", "lastv3"):
            self.assertIn(value, output)

    def test_unsupported_saved_model_flag_is_rejected(self):
        for flag in ("tj", "long_range"):
            with self.subTest(flag=flag), \
                 patch.object(recipe.yaml, "safe_load", return_value={flag: True}), \
                 contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    recipe.main(["1c-u4", "--seed", "123", "--exp-name", "test"])

    def test_incompatible_model_choices_are_rejected(self):
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                recipe.main(["1c-u4", "--seed", "123", "--model", "saved",
                    "--jastrow", "new", "--edge", "on", "--exp-name", "test"])
            with self.assertRaises(SystemExit):
                recipe.main(["1c-u4", "--seed", "123", "--model", "final",
                    "--jastrow", "new", "--edge", "on", "--exp-name", "test",
                    "--override", "model.n_det=2"])
            with self.assertRaises(SystemExit):
                recipe.main(["1c-u4", "--seed", "123", "--model", "final",
                    "--jastrow", "new", "--edge", "on", "--exp-name", "test",
                    "--override", "thermal.minsr_method=2"])

    def test_execute_records_source_and_seed(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(recipe.subprocess, "call", return_value=0) as call:
            result, _ = self.invoke(["1c-u4", "--seed", "123", "--model", "final",
                "--jastrow", "new", "--edge", "on", "--exp-name", "test",
                "--folder", directory, "--execute"])
            self.assertEqual(result, 0)
            self.assertEqual(call.call_count, 1)
            manifest = json.loads((Path(directory)/"runs/thermal/test/figure_recipe.json").read_text())
            self.assertEqual(manifest["explicit_settings"]["seed"], 123)
            self.assertEqual(manifest["explicit_settings"]["model.name"], "lastv3")
            self.assertEqual(len(manifest["source_sha256"]), 64)
            source = recipe.ROOT / manifest["source_configuration"]
            self.assertEqual((Path(directory)/"runs/thermal/test/historical_config.yaml").read_bytes(),
                             source.read_bytes())

if __name__ == "__main__":
    unittest.main()
