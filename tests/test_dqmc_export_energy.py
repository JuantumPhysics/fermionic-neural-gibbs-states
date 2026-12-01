"""Check DQMC energy conversion and separate directional hopping values."""
import tempfile
import unittest
from pathlib import Path
from dqmc.export_energy import read_energy


class DQMCEnergyExportTest(unittest.TestCase):
    def make_folder(self, folder, shifted='false'):
        p = Path(folder)
        p.joinpath('model_summary.toml').write_text(f'''beta=0.5
dtau=0.1
[Geometry.UnitCell]
orbitals=1
[Geometry.Lattice]
L=[4,4]
periodic=[true,true]
[TightBindingModel.onsite_energy]
e_mean=[0.0]
e_std=[0.0]
[[TightBindingModel.hopping]]
HOPPING_ID=1
t_std=0.0
[[TightBindingModel.hopping]]
HOPPING_ID=2
t_std=0.0
[HubbardModel]
U_orbital_ids=[1]
U_mean=[2.0]
U_std=[0.0]
shifted={shifted}
''')
        p.joinpath('global_stats.csv').write_text('MEASUREMENT MEAN_R MEAN_I STD\ndensity 1.0 0 0\nchemical_potential 0 0 0\n')
        p.joinpath('local_stats.csv').write_text('MEASUREMENT ID_TYPE ID MEAN_R MEAN_I STD\n'
             'hopping_energy HOPPING_ID 1 -0.1 0 0\nhopping_energy HOPPING_ID 2 -0.2 0 0\n'
             'hubbard_energy ORBITAL_ID 1 -0.05 0 0\n')
        return p

    def test_shifted_hubbard_conversion_and_distinct_directions(self):
        with tempfile.TemporaryDirectory() as folder:
            result = read_energy(self.make_folder(folder))
            self.assertAlmostEqual(result['hopping_energy'], -4.8)
            self.assertAlmostEqual(result['measured_hubbard_energy'], -0.8)
            self.assertAlmostEqual(result['unshifted_interaction_correction'], 8.)
            self.assertAlmostEqual(result['energy'], 2.4)

    def test_unshifted_model_does_not_apply_extra_shift(self):
        with tempfile.TemporaryDirectory() as folder:
            result = read_energy(self.make_folder(folder, shifted='true'))
            self.assertEqual(result['unshifted_interaction_correction'], 0.)
            self.assertAlmostEqual(result['energy'], -5.6)

    def test_short_periodic_lattice_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            p = self.make_folder(folder)
            metadata = p / 'model_summary.toml'
            metadata.write_text(metadata.read_text().replace('L=[4,4]', 'L=[2,2]'))
            with self.assertRaisesRegex(ValueError, 'double-count'):
                read_energy(p)


if __name__ == '__main__':
    unittest.main()
