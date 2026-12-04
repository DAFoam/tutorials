#!/usr/bin/env python
"""
Select the fvSource design variables for the gradient check (runScript.py -task check_totals): the x and y
components of fvSource in the cells closest to 10 representative points (stagnation point, shoulder, separation,
recirculation, shear layer, near and far wake, upstream), i.e., 20 design variables. Writes checkDVs.json.
The design variable index is globalCell*2 + component, where globalCell numbers the cells processor by processor
(processor0 first), so the case must stay decomposed as in the check run (processor*/constant/polyMesh).
Needs the serial cell centres: postProcess -func writeCellCentres -time <time> (default time 0.0035).
Usage: python selectCheckDVs.py [-time 0.0035]
"""

import argparse
import glob
import gzip
import json
import os
import re
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("-time", help="time folder with the serial cell centres C", type=str, default="0.0035")
args = parser.parse_args()

# representative points (x, y) in m, D = 1 m at the origin
points = {
    "stagnation (-0.55, 0)": (-0.55, 0.0),
    "shoulder (0, 0.55)": (0.0, 0.55),
    "separation (0.4, 0.4)": (0.4, 0.4),
    "recirculation (0.8, 0)": (0.8, 0.0),
    "recirculation (1.2, 0.2)": (1.2, 0.2),
    "shear layer (1, 0.6)": (1.0, 0.6),
    "near wake (2, 0)": (2.0, 0.0),
    "wake (3, 0.3)": (3.0, 0.3),
    "far wake (6, 0)": (6.0, 0.0),
    "upstream (-3, 0)": (-3.0, 0.0),
}


def readText(path):
    """Return the text of an OpenFOAM file, which may be gzip compressed (path or path.gz)."""
    if os.path.exists(path):
        return open(path).read()
    return gzip.open(path + ".gz", "rt").read()


def readList(text):
    """Return the first OpenFOAM list (n ( ... )) of a file as an array of floats."""
    m = re.search(r"\n(\d+)\s*\n?\(\s*(.*?)\n\)", text, re.S)
    vals = np.array(m.group(2).replace("(", " ").replace(")", " ").split(), dtype=float)
    n = int(m.group(1))
    return vals.reshape(n, -1) if vals.size > n else vals


# serial cell centres
C = readList(readText(os.path.join(args.time, "C")).split("internalField")[1])

# global (processor by processor) cell index of each serial cell
nProcs = len(glob.glob("processor*"))
serialToGlobal = np.zeros(len(C), dtype=int)
offset = 0
for p in range(nProcs):
    addr = readList(readText("processor%d/constant/polyMesh/cellProcAddressing" % p)).astype(int)
    serialToGlobal[addr] = offset + np.arange(len(addr))
    offset += len(addr)
assert offset == len(C), "the processor cells do not match the serial mesh"

dvs = []
for name, (x, y) in points.items():
    cell = int(np.argmin((C[:, 0] - x) ** 2 + (C[:, 1] - y) ** 2))
    g = int(serialToGlobal[cell])
    for comp, cname in ((0, "x"), (1, "y")):
        dvs.append({"index": 2 * g + comp, "name": "%s %s" % (name, cname), "x": float(C[cell, 0]), "y": float(C[cell, 1])})
        print("%-30s cell %5d at (%.3f, %.3f) -> DV %d" % (name + " " + cname, cell, C[cell, 0], C[cell, 1], 2 * g + comp))
json.dump(dvs, open("checkDVs.json", "w"), indent=1)
