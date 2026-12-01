"""Exercise the spinless reference CLI against independently checked ED.

The exact values were independently checked via the 2x2 canonical trace and
full-sum thermal purification in check_exact_thermofield.py. A fixed-seed TPQ
estimate has sampling error; the test uses wide tolerance, not a claim that
bootstrap errors are calibrated in every regime.
"""
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / 'tpq/spinless_reference.py'
env = os.environ.copy()
env.update(PYTHONDONTWRITEBYTECODE='1', PYTHONPATH=str(ROOT), OPENBLAS_NUM_THREADS='1')
with tempfile.TemporaryDirectory(prefix='finiteT-spinless-cli-') as tmp:
    def run(prefix, *extra, check=True):
        return subprocess.run([sys.executable, str(SCRIPT), '--out-prefix', str(prefix), *extra],
                              cwd=ROOT, env=env, check=check, capture_output=True, text=True)
    a, b = Path(tmp)/'a', Path(tmp)/'b'
    run(a); run(b)
    assert a.with_suffix('.csv').read_bytes() == b.with_suffix('.csv').read_bytes()
    assert a.with_suffix('.json').read_bytes() == b.with_suffix('.json').read_bytes()
    with a.with_suffix('.csv').open() as f:
        rows = list(csv.DictReader(f))
    exact = {0.: 2/3, .5: -0.6816404352647416, 1.: -1.3196576380298448,
             2.: -1.5453121088121895}
    for row in rows:
        beta = float(row['beta']); value = float(row['exact_energy'])
        tpq = float(row['tpq_energy']); stderr = float(row['tpq_bootstrap_stderr'])
        assert abs(value - exact[beta]) < 1e-10
        assert stderr > 0 and abs(tpq - value) < 5 * stderr
    meta = json.loads(a.with_suffix('.json').read_text())
    assert meta['method'] == 'dense_exact_propagation_norm_weighted_trace'
    assert (meta['seed'], meta['bootstrap_seed'], meta['hilbert_dimension']) == (1234, 5678, 6)
    data_before = a.with_suffix('.csv').read_bytes()
    assert run(a, check=False).returncode != 0
    assert a.with_suffix('.csv').read_bytes() == data_before
    blocked = run(Path(tmp)/'limited', '--max-states', '5', check=False)
    assert blocked.returncode != 0 and 'exceeds --max-states' in blocked.stderr
print('Spinless dense-reference CLI: exact, seeded TPQ, metadata and guards passed')
