"""
Helpers to distribute inference over an LSF cluster as an array job.
"""

from pathlib import Path
import re
import shlex
import subprocess
from typing import Optional


def partition_bounds(num_rows: int, num_partitions: int, partition_id: int):
    """
    Start and end (exclusive) row of a partition, when `num_rows` rows are divided as
    evenly as possible into `num_partitions` consecutive partitions.

    `partition_id` is 1-based, like the index of an LSF array job.
    """
    if not 1 <= partition_id <= num_partitions:
        raise ValueError(
            f"Partition id {partition_id} is not between 1 and {num_partitions}."
        )
    start = (partition_id - 1) * num_rows // num_partitions
    end = partition_id * num_rows // num_partitions
    return start, end


def partition_output(output_dir, num_partitions: int, partition_id: int) -> Path:
    """Predictions file of a partition. Zero-padded, so that they sort in row order."""
    width = len(str(num_partitions))
    return (
        Path(output_dir)
        / f"predictions_part_{partition_id:0{width}d}_of_{num_partitions}.feather"
    )


def partition_glob(output_dir, num_partitions: int) -> str:
    """Shell pattern matching the predictions files of all partitions."""
    width = len(str(num_partitions))
    return f"{shlex.quote(str(output_dir))}/predictions_part_{'[0-9]' * width}_of_{num_partitions}.feather"


def array_job_command(
    command: str,
    job_name: str,
    num_jobs: int,
    log_dir,
    queue: str,
    cores: int,
    gpus: int = 1,
    project: Optional[str] = None,
    max_concurrent: Optional[int] = None,
) -> list:
    """
    The `bsub` call for an array job of `num_jobs` tasks, each running `command`
    (a shell command, in which $LSB_JOBINDEX is the 1-based index of the task).
    """
    array = f"{job_name}[1-{num_jobs}]"
    if max_concurrent is not None:
        array += f"%{max_concurrent}"
    bsub = ["bsub", "-J", array, "-q", queue, "-n", str(cores)]
    if gpus > 0:
        bsub += ["-gpu", f"num={gpus}"]
    if project is not None:
        bsub += ["-P", project]
    bsub += ["-o", str(Path(log_dir) / f"{job_name}_%I.log"), command]
    return bsub


def dependent_job_command(
    command: str,
    job_name: str,
    depends_on: str,
    log_dir,
    cores: int,
    queue: Optional[str] = None,
    project: Optional[str] = None,
) -> list:
    """
    The `bsub` call for a job running `command` once the job (or all of the tasks of
    the array job) with id `depends_on` finished successfully.
    """
    bsub = ["bsub", "-J", job_name, "-n", str(cores), "-w", f"done({depends_on})"]
    if queue is not None:
        bsub += ["-q", queue]
    if project is not None:
        bsub += ["-P", project]
    bsub += ["-o", str(Path(log_dir) / f"{job_name}.log"), command]
    return bsub


def submit(bsub: list, dry_run: bool = False, placeholder: str = "<job id>") -> str:
    """
    Run a `bsub` call and return the id of the submitted job.
    With `dry_run`, only print the call, and return `placeholder`.
    """
    print(shlex.join(bsub))
    if dry_run:
        return placeholder
    result = subprocess.run(bsub, check=True, capture_output=True, text=True)
    print(result.stdout.strip())
    match = re.search(r"Job <(\d+)>", result.stdout)
    if match is None:
        raise RuntimeError(f"Could not find the job id in: {result.stdout!r}")
    return match.group(1)
