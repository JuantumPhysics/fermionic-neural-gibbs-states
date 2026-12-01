"""Check the NetKet convergence callback at the legacy pre-update point."""
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import netket as nk
from netket.callbacks import ConvergenceStopping
from fidelity.src.driver.fidelity import InfidelityOptimizer, _legacy_convergence_callback

callback = _legacy_convergence_callback(
    ConvergenceStopping(0.5, smoothing_window=2, patience=1)
)
driver = SimpleNamespace(_loss_name="Infidelity")
# Smoothed values: 0.8, 0.6, 0.3, 0.15; stop after two at/below target.
actual = [callback(i, {"Infidelity": SimpleNamespace(mean=value)}, driver)
          for i, value in enumerate((0.8, 0.4, 0.2, 0.1))]
assert actual == [True, True, True, False], actual
if hasattr(nk.driver, "AbstractDriver"):
    # The application also passes this callback via callback=, rather than
    # target_infidelity=. Confirm the driver adapts that route as well.
    class Probe:
        def _run_legacy_iteration(self, n_iter, out, *args, callback, **kwargs):
            return callback[0](0, {"Infidelity": SimpleNamespace(mean=0.8)}, driver)

    external = ConvergenceStopping(0.5, smoothing_window=2, patience=1)
    assert InfidelityOptimizer.run(Probe(), 1, callback=[external]) is True
print("Convergence callback preserves smoothing and patience behavior")
