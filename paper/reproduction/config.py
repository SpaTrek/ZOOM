"""Portable paths and resource settings for the paper analyses."""
from dataclasses import dataclass
import os
from pathlib import Path


def available_cpus():
    """Respect the CPUs allocated to the current process."""
    affinity = (
        len(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else (os.cpu_count() or 1)
    )
    allocation = os.environ.get("SLURM_CPUS_PER_TASK")
    return min(affinity, int(allocation)) if allocation else affinity


@dataclass(frozen=True)
class Paths:
    data: Path
    sources: Path
    output: Path
    n_jobs: int

    @classmethod
    def from_env(cls):
        paper = Path(__file__).resolve().parents[1]
        n_jobs = int(os.environ.get("ZOOM_N_JOBS", available_cpus()))
        if n_jobs < 1 or n_jobs > available_cpus():
            raise ValueError(
                "ZOOM_N_JOBS must be between 1 and the allocated CPU count."
            )
        return cls(
            Path(os.environ.get("ZOOM_DATA_ROOT", paper / "data" / "AHBA_sc"))
            .expanduser()
            .resolve(),
            Path(os.environ.get("ZOOM_SOURCE_DATA", paper / "data" / "source_data"))
            .expanduser()
            .resolve(),
            Path(os.environ.get("ZOOM_OUTPUT_ROOT", paper / "results"))
            .expanduser()
            .resolve(),
            n_jobs,
        )

    def input(self, relative):
        """Prefer newly generated results, then the downloaded data bundle."""
        relative = Path(relative)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Use a path relative to the AHBA_sc data directory.")
        candidates = [self.output / "derived" / relative, self.data / relative]
        for path in candidates:
            if path.is_file():
                return path
        raise FileNotFoundError(
            f"Missing input: {relative}. Set ZOOM_DATA_ROOT to the extracted AHBA_sc "
            "directory, or run the analysis stage that generates this file."
        )

    def result(self, relative):
        """Write derived data separately from the downloaded inputs."""
        relative = Path(relative)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Use a path relative to the derived-results directory.")
        path = self.output / "derived" / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    def figure(self, name):
        path = self.output / "figures" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        return path
