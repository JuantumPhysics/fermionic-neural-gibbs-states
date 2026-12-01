"""Run the manuscript panel plots from the packaged, standardized data.

The panel-specific scripts contain the scientific calculations and plotting;
this module gives them a common, safe entry point for the command line and
Jupyter notebooks.
"""
from pathlib import Path
import argparse
import subprocess
import sys

ANALYSIS = Path(__file__).resolve().parent

# Values are (script suffix, description). These are panel plots, not a
# pixel-identical recreation of the paper's multi-panel page compositions.
PANELS = {
    '1a': ('1a', '4x4 spinless: V=1 energies and exact reference'),
    '1b': ('1b', '4x4 spinless: V=6.5 energies and TPQ band'),
    '1c': ('1c', '4x4 Hubbard energies and TPQ references'),
    '2a': ('2a', '8x8 Hubbard energies and dQMC'),
    '2b': ('2b', '8x8 connected spin correlations by displacement'),
    '2c': ('2c', '8x8 radial spin correlations'),
    '2d': ('2d', '8x8 spin structure factor maps'),
    '2e': ('2e', '8x8 spin structure factor along momentum path'),
    '3': ('3', 'ground-state convergence: momentum'),
    '4': ('4', 'ground-state convergence: momentum and sample count'),
    '5left': ('5left', 'ground-state sample count versus iteration'),
    '5right': ('5right', 'ground-state sample count versus elapsed time'),
    '6': ('6', 'ground-state convergence: burn-in'),
    '7left': ('7left', 'ground-state depth versus iteration'),
    '7right': ('7right', 'ground-state depth versus elapsed time'),
    '8left': ('8left', 'ground-state width versus iteration'),
    '8right': ('8right', 'ground-state width versus elapsed time'),
    '9': ('9', 'ground-state orbital-network width'),
    '10': ('10', 'integrated infidelity: edge-interaction ablation'),
    '11': ('11', 'ground-state convergence: learning rate'),
    '12': ('12', '8x8 ground-state hyperparameter comparison'),
    '13left': ('13left', '4x4 Hubbard z-score with combined uncertainty'),
    '13center': ('13center', '4x4 Hubbard energy difference per site'),
    '13right': ('13right', '4x4 Hubbard relative energy bias'),
    '14': ('14', '4x4 Hubbard doublon: single-site NQS values'),
    '14spatial': ('14_spatial', 'optional Fig. 14 alternative: spatially averaged NQS values'),
    '15': ('15', '8x8 Hubbard energy difference relative to dQMC'),
    '16': ('16', '8x8 dQMC average sign'),
}
GROUPS = {
    'l4': ('1a', '1b', '1c', '13left', '13center', '13right', '14', '14spatial'),
    'l8': ('2a', '2b', '2c', '2d', '2e', '10', '15', '16'),
    'optimization': ('3', '4', '5left', '5right', '6', '7left', '7right',
                     '8left', '8right', '9', '11', '12'),
}
# The alternate Fig. 14 is explicitly requested by name, not included in a
# default group render.
DEFAULTS = {group: tuple(panel for panel in panels if panel != '14spatial')
            for group, panels in GROUPS.items()}


def render_panel(panel, output_dir, *, normalization='factor4', image_format='pdf'):
    """Render one panel, returning its new path; never overwrite an output.

    For 2D/E, factor4 includes a factor of four and unscaled omits it.
    Other panels ignore the normalization option.
    """
    if panel not in PANELS:
        raise ValueError(f'Unknown panel {panel!r}; choose from {", ".join(PANELS)}')
    if normalization not in ('factor4', 'unscaled'):
        raise ValueError('normalization must be factor4 or unscaled')
    if image_format not in ('pdf', 'png', 'svg'):
        raise ValueError('format must be pdf, png or svg')
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / f'fig{panel}.{image_format}'
    if output.exists():
        raise FileExistsError(f'Refusing to overwrite {output}; choose a new directory')
    command = [sys.executable, str(ANALYSIS / f'plot_fig{PANELS[panel][0]}.py'), str(output)]
    if panel in ('2d', '2e'):
        command.extend(['--normalization', normalization])
    subprocess.run(command, check=True)
    return output


def main(group):
    parser = argparse.ArgumentParser(description=f'Plot {group} manuscript panels from clean packaged data.')
    parser.add_argument('panels', nargs='*', metavar='PANEL',
                        help='panels to plot; default is the complete group')
    parser.add_argument('--output-dir', type=Path, help='directory for new plots')
    parser.add_argument('--format', choices=('pdf', 'png', 'svg'), default='pdf')
    parser.add_argument('--normalization', choices=('factor4', 'unscaled'), default='factor4',
                        help='Fig. 2D/E structure factor: factor-four or unscaled normalization')
    parser.add_argument('--list', action='store_true', help='list panels without plotting')
    args = parser.parse_args()
    if args.list:
        for panel in GROUPS[group]:
            print(f'{panel:>8}  {PANELS[panel][1]}')
        return
    if args.output_dir is None:
        parser.error('--output-dir is required to plot')
    panels = args.panels or DEFAULTS[group]
    unknown = [panel for panel in panels if panel not in GROUPS[group]]
    if unknown:
        parser.error(f'unknown panel {unknown[0]!r}; use --list for available panels')
    if len(set(panels)) != len(panels):
        parser.error('a panel was specified more than once')
    existing = [args.output_dir / f'fig{panel}.{args.format}' for panel in panels
                if (args.output_dir / f'fig{panel}.{args.format}').exists()]
    if existing:
        parser.error(f'output already exists: {existing[0]}; choose a new directory')
    for panel in panels:
        print(f'Plotting {panel}: {PANELS[panel][1]}', flush=True)
        output = render_panel(panel, args.output_dir, normalization=args.normalization,
                              image_format=args.format)
        print(f'  {output}', flush=True)

