"""Configure the disposable tutorial copy for a short preprocessing and primal API test."""

import re
import sys
from decimal import Decimal
from pathlib import Path

MAX_STEPS = 5


def limit_time_steps(path):
    """Cap the physical or pseudo-time loop and ensure restart fields are written."""
    text = path.read_text()

    def entry(key):
        return re.search(rf"^{key}\s+([^;]+);", text, re.MULTILINE).group(1).strip()

    start = Decimal(entry("startTime"))
    dt = Decimal(entry("deltaT"))
    end = min(Decimal(entry("endTime")), start + MAX_STEPS * dt)
    # Keep per-step reference fields, but write only the final step for restart-only stages.
    steps = int((end - start) / dt)
    interval = int(entry("writeInterval")) if entry("writeControl") == "timeStep" else steps
    for key, value in (("endTime", format(end, "f")), ("writeControl", "timeStep"), ("writeInterval", min(interval, steps))):
        text = re.sub(rf"^({key}\s+)[^;]+;", rf"\g<1>{value};", text, flags=re.MULTILINE)
    path.write_text(text)


def limit_driver(path):
    """Relax primal convergence and bound coupled and JST nonlinear iterations."""
    text = path.read_text()
    text = re.sub(r'("primalMinResTol"\s*:\s*)[\d.eE+-]+', r"\g<1>0.9", text)
    text = re.sub(r"(om\.NonlinearBlockGS\(\s*maxiter\s*=\s*)\d+", r"\g<1>2", text)
    if '"solverName": "DARhoJSTFoam"' in text:
        # JST uses the final active solver's relTol for the residual check.
        text = re.sub(r'("ANK":\s*\{[^}]*?"relTol":\s*)[\d.eE+-]+', r"\g<1>0.9", text)
        text = re.sub(r'("maxIters":\s*)\d+', rf"\g<1>{MAX_STEPS}", text)
        text = re.sub(r'("turbDecoupledIters":\s*)\d+', r"\g<1>2", text)
        text = re.sub(r'("NK":\s*\{[^}]*?"active":\s*)True', r"\g<1>False", text)
    path.write_text(text)


# Include templates copied over system/controlDict between preprocessing stages.
case = Path(".")
for control in case.glob("**/system/controlDict*"):
    limit_time_steps(control)
for name in sys.argv[1:]:
    limit_driver(Path(name))
# The steady spin-up helpers run to endTime to produce their named restart.
# Only the Ramp reference helpers also need a relaxed residual acceptance check.
for helper in case.rglob("runPrimal.py"):
    limit_driver(helper)
if Path("unsteadyRef.py").is_file():
    limit_driver(Path("unsteadyRef.py"))
