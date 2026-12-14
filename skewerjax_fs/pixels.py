"""How the spectra converge with the pixels (notebook 1): fake_spectra on several pixel grids from one read of the
snapshot, the nested grids that share their pixel centres, and the differences between two spectra.

fake_spectra has one sampling parameter, the number of pixels ``nbins`` (or their width ``res``): each cell is always
sampled at the same points of its chord, and ``nbins`` sets the pixels on which its profile is evaluated. Its C engine,
``_Particle_Interpolate``, is the only place the number enters; the reading, the gas physics and the cell selection do
not depend on it. ``run_fake_spectra_grids`` therefore calls the engine once per grid on the arrays of each file of the
snapshot, which gives what one ``Spectra(nbins=n)`` per grid would give, with one read of the snapshot per line instead
of one per line and grid. Every call checks that the wrapped engine returns fake_spectra's own result on the instance's
grid.

The grids are nested by factors of 3 (``pixel_grids``): the centre of pixel i of grid n is the centre of pixel
3 i + 1 of grid 3 n, so the finer grid gives the values at the same velocities, without interpolation (``on_grid``).

fake_spectra is the version ``versions.FS_VERSION`` (its build in ``external/builds/``).
"""

from __future__ import annotations

import contextlib
import io
import tempfile
import time

import numpy as np
from skewerjax.simulations.modes import AXIS

from skewerjax_fs.sweeps import FS_LINES, SNAP


def pixel_grids(n0: int, levels: int) -> np.ndarray:
    """The nested pixel counts n0, 3 n0, ..., 3^(levels - 1) n0: every grid holds the centres of the coarser ones."""
    if n0 < 1 or levels < 1:
        raise ValueError(f"n0 and levels must be positive, got {n0} and {levels}.")
    return int(n0) * 3 ** np.arange(int(levels))


def on_grid(x, n: int) -> np.ndarray:
    """The values of ``x`` (..., N), on a grid of N pixels of the same span, at the centres of a grid of ``n`` pixels:
    N / n must be an odd integer (the grids of ``pixel_grids``)."""
    x = np.asarray(x)
    N = x.shape[-1]
    r, rem = divmod(N, int(n))
    if rem or r % 2 == 0:
        raise ValueError(f"the centres of {n} pixels are centres of {N} pixels only when {N} / {n} is an odd integer.")
    return x[..., (r - 1) // 2 :: r]


def relative_l2(a, b) -> np.ndarray:
    """||a - b|| / ||b|| over the last axis (float64): dominated by the pixels that absorb, not by the far wings."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return np.linalg.norm(a - b, axis=-1) / np.linalg.norm(b, axis=-1)


def rms_flux(tau_a, tau_b) -> np.ndarray:
    """The rms over the last axis of F_a - F_b, with F = exp(-tau) in float64."""
    a, b = np.asarray(tau_a, dtype=np.float64), np.asarray(tau_b, dtype=np.float64)
    return np.sqrt(np.mean(np.square(np.exp(-a) - np.exp(-b)), axis=-1))


def compare(tau_a, tau_b) -> dict:
    """The difference of two optical depths on the same pixels (..., N): {"tau": ||delta tau|| / ||tau_b||, "F": rms delta F}."""
    return dict(tau=relative_l2(tau_a, tau_b), F=rms_flux(tau_a, tau_b))


def run_fake_spectra_grids(snap_base, X, Z, H, nbins, *, lines=FS_LINES, snap: int = SNAP) -> tuple:
    """fake_spectra (its ``Spectra``, its defaults for TNG) on the skewers (X, Z) [cMpc] along y, on every pixel grid of
    ``nbins``, from one read of the snapshot per line: ({n: tau (N_lines, N_sk, n)}, info).

    The engine of fake_spectra (``Spectra._do_interpolation_work``, which calls ``_Particle_Interpolate`` with
    ``self.nbins``) is wrapped on the instance so that each file's arrays go through it once per grid; the sums over
    the files are fake_spectra's own (``compute_spectra``: ``result += tresult``, file by file). The pixels of grid n
    are fake_spectra's: [j, j + 1) v_max / n. The save file goes to a temporary folder removed afterwards. fake_spectra
    is ``versions.FS_VERSION``; ``info`` says which."""
    from skewerjax_fs.versions import FS_VERSION, FS_VERSIONS, spectra_class

    Spectra = spectra_class()  # the build of FS_VERSION

    grids = [int(n) for n in sorted(set(int(n) for n in nbins))]
    cofm = np.column_stack([X, np.zeros_like(X), Z]) / H.code_length_cMpc  # [ckpc/h]
    axis = np.full(np.size(X), AXIS, dtype=np.int32)
    out = {n: [] for n in grids}
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="fs_pixels_") as work, contextlib.redirect_stdout(io.StringIO()):
        fs = Spectra(
            snap,
            str(snap_base),
            cofm,
            axis,
            nbins=grids[0],
            res=None,
            savefile="t.hdf5",
            savedir=work,
            reload_file=True,
            quiet=True,
        )
        engine = fs._do_interpolation_work
        for line in lines:
            acc = {}

            def every_grid(*args, acc=acc):
                own, seg = fs.nbins, {}
                try:
                    for n in grids:
                        fs.nbins = n
                        seg[n] = engine(*args)
                        acc[n] = seg[n].copy() if n not in acc else acc[n] + seg[n]
                finally:
                    fs.nbins = own
                return seg[own]

            fs._do_interpolation_work = every_grid
            try:
                own = np.asarray(fs.get_tau(*line, force_recompute=True))
            finally:
                fs._do_interpolation_work = engine
            if not np.array_equal(own, acc[grids[0]]):  # the instance's own grid, through fake_spectra's path
                raise RuntimeError("the wrapped engine did not reproduce fake_spectra's own grid.")
            for n in grids:
                out[n].append(acc[n])
    info = dict(
        nbins=grids,
        dv={n: fs.vmax / n for n in grids},
        vmax=float(fs.vmax),
        kernel=int(fs.kernel_int),
        tautail=float(fs.tautail),
        tautail_metals=float(fs.tautail * FS_VERSIONS[FS_VERSION]["metal_tautail_factor"]),  # bee01c8: tautail / 1000
        fs_version=FS_VERSION,
        seconds=time.perf_counter() - t0,
    )
    return {n: np.stack(out[n]) for n in grids}, info
