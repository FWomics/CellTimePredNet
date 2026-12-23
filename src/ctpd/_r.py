"""Explicit optional R backend; no shell interpolation or package auto-installation."""
from pathlib import Path
import shutil
import subprocess


def run_r(script, mode, directory, rscript="Rscript"):
    executable = shutil.which(rscript)
    if executable is None:
        raise RuntimeError("Rscript is unavailable; install the R dependencies")
    directory = Path(directory).resolve()
    command = [executable, str(Path(__file__).parent / "r" / script), mode, str(directory)]
    with (directory / f"{mode}.log").open("w") as log:
        result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=False)
    if result.returncode:
        log_path = directory / (mode + ".log")
        detail = "\n".join(log_path.read_text(errors="replace").splitlines()[-12:])
        raise RuntimeError(f"R backend failed ({result.returncode}); see {log_path}\n{detail}")
