"""SkewerJAX-fake_spectra: SkewerJAX against fake_spectra, the reference code for spectra from simulations, on the same
skewers, pixels and lines.

* ``campaign``: the scaling campaign of notebooks 4 and 5: its four sweeps (skewers, resolution, box, CPUs), the CPU
  sets of this machine, the plan of runs, and the rows the notebooks plot (``rows``);
* ``sweeps``: one run of the campaign (the worker: one simulation, skewers per side, axis, line set, CPU set and setup,
  in a fresh process, timed and sampled stage by stage; ``scripts/run_scaling.py`` launches it) and its records
  (``load_records``, ``aggregate``, the stages of the figures);
* ``monitor``: the machine around a run: the check that it is quiet before, the watch for interference during it, the
  cause of a failure;
* ``measure``: the tools of a run: the cold page cache, the memory sampler, the machine, the worker's record;
* ``report``: the tables of notebooks 4 and 5;
* ``versions``: which fake_spectra runs (``FS_VERSION``: ``$SKEWERJAX_FS_VERSION``, default ``bee01c8``; each version
  built apart in ``external/builds/``, its results in ``results/fs_<commit>/``), and the versions the stored results
  were measured with (``VALIDATED``) against the installed ones (``compare``, reported by ``tests/check.py``);
* ``pixels``: the convergence with the pixels (notebook 1): fake_spectra on several pixel grids from one read of the
  snapshot (``run_fake_spectra_grids``), the nested grids and the differences between two spectra;
* ``switches``: the default against the matched mode, one option at a time (notebook 2; and in notebook 3, the default
  with fake_spectra's box conventions): both modes read from SkewerJAX-core (``mode_spec``), the switches between them,
  and the density of the pieces along the skewer;
* ``plotting``: the figures of the notebooks; ``dag``: the pipeline with fake_spectra (``FS_DAG``).

Built on SkewerJAX-core (``skewerjax``); fake_spectra is imported only inside the functions that run it, from the build
of ``versions.FS_VERSION``: importing this package puts that build first on ``sys.path`` (``versions.use_fake_spectra``),
so anything that imports ``skewerjax_fs`` first gets that version of fake_spectra.
"""

from skewerjax_fs import versions as _versions

__version__ = "0.1.0"
_versions.use_fake_spectra(strict=False)  # the build of FS_VERSION, when it is built (else spectra_class says how)
