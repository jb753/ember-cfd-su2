"""Archive the previous run's SU2 log, so each run in a workdir keeps its own."""

from glob import glob
import os
import re

_re_log_index = re.compile(r"^log_(\d+)\.txt$")


def archive_log(workdir, name="log.txt"):
    """Rename an existing log in ``workdir`` to the next free ``log_NNN.txt``."""
    log_path = os.path.join(workdir, name)
    if not os.path.exists(log_path):
        return
    indices = [
        int(m.group(1))
        for f in glob(os.path.join(workdir, "log_*.txt"))
        if (m := _re_log_index.match(os.path.basename(f)))
    ]
    n = max(indices, default=-1) + 1
    os.rename(log_path, os.path.join(workdir, f"log_{n:03d}.txt"))
