"""The pipeline of SkewerJAX-fake_spectra as data: SkewerJAX-core's specification (``skewerjax.utils.dag.CORE_DAG``: the
gas, the skewers, the deposition and tau) with fake_spectra, the external reference: it reads the same snapshot and its
optical depth is compared with SkewerJAX's. ``plotting.plot_dag(external=True)`` draws it (notebook 2); the README's
diagram and module tree are ``readme_blocks()``, to paste between the README's markers after a change::

    python -c "from skewerjax_fs.dag import readme_blocks; print(readme_blocks()['pipeline'])"
"""

from __future__ import annotations

from pathlib import Path

from skewerjax.utils.dag import CORE_DAG, DagEdge, DagNode
from skewerjax.utils.dag import readme_blocks as _readme_blocks

PACKAGE = Path(__file__).resolve().parent  # skewerjax_fs/

FS_DAG = CORE_DAG.extend(
    nodes={
        "fake_spectra": DagNode(
            "fake_spectra",
            "external reference",
            "external reference",
            "skewerjax_fs.sweeps, skewerjax_fs.pixels",
            "external",
            "run_fake_spectra, run_fake_spectra_grids",
        )
    },
    external=(
        DagEdge(
            "simulation",
            "fake_spectra",
            "external",
            None,
            ("skewerjax_fs.sweeps:run_fake_spectra", "skewerjax_fs.pixels:run_fake_spectra_grids"),
        ),
        DagEdge("fake_spectra", "tau", "external", "compared", ("skewerjax.core.optical_depth:compute_optical_depth",)),
    ),
    notebooks={
        "simulation": "1, 2, 3, 4",
        "deposition": "2",
        "tau": "1, 2, 3, 4",
        "fake_spectra": "1, 2, 3, 4",
    },
    grid={"fake_spectra": (4, -2)},
    routes={("simulation", "fake_spectra"): "around"},
    ports={("fake_spectra", "tau"): (1, 1)},
    legend=((0,), -2.35),
)


def readme_blocks() -> dict:
    """The generated blocks of this README: the pipeline with fake_spectra (Mermaid) and the module tree."""
    return _readme_blocks(FS_DAG, PACKAGE, external=True)
