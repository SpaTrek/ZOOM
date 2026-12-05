"""Propagate each surrogate's random state to upstream eigenmode rotations."""
from eigenstrapping import SurfaceEigenstrapping
from eigenstrapping.rotations import rotate_matrix


class SeededSurfaceEigenstrapping(SurfaceEigenstrapping):
    """Retain upstream fitting/resampling while making rotations reproducible.

    The tested upstream rotate_modes calls rotate_matrix without forwarding
    self._rs. Supplying the per-surrogate state also makes serial and process-
    parallel generation agree, without modifying global NumPy state.
    """

    def rotate_modes(self, emodes, gen=True):
        if not gen:
            raise ValueError("Cached rotation banks are not supported by this adapter.")
        return rotate_matrix(emodes, seed=self._rs)
