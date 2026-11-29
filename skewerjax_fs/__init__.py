"""SkewerJAX-fake_spectra: SkewerJAX against fake_spectra, the reference code for spectra from simulations, on the same
skewers, pixels and lines.

* ``sweeps``: the scaling runs of notebooks 3 and 4 (one run per simulation, skewers per side, axis and setup, in a fresh
  process, timed and sampled stage by stage; ``scripts/run_scaling.py`` launches them) and their records (``load_records``,
  ``sweep_table``, the stages of the figures);
* ``measure``: the tools of a run: the cold page cache, the memory sampler, the machine, the worker's record;
* ``versions``: the versions the stored results were measured with (``VALIDATED``) against the installed ones
  (``compare``, reported by ``tests/check.py``);
* ``pixels``: the convergence with the pixels (notebook 1): fake_spectra on several pixel grids from one read of the
  snapshot (``run_fake_spectra_grids``), the nested grids and the differences between two spectra;
* ``switches``: the default against the matched mode, one option at a time (notebook 2): both modes read from
  SkewerJAX-core (``mode_spec``), the switches between them, and the density of the pieces along the skewer;
* ``plotting``: the figures of the notebooks; ``dag``: the pipeline with fake_spectra (``FS_DAG``).

Built on SkewerJAX-core (``skewerjax``); fake_spectra is imported only inside the functions that run it.
"""

__version__ = "0.1.0"
