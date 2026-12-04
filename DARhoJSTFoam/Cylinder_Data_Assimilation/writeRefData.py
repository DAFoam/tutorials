#!/usr/bin/env python
"""
Write the reference data of the field inversion from the DARhoJSTFoam URANS run in unsteadyJSTRef/average
(runUnsteady.sh: restart from the developing vortex shedding, fields written every 10 time steps over 1.0 s),
averaged over the developed shedding t > tStart (after the restart):
- 0/UData and 0/pData (and 0.orig/): the time averages of U and p over the written times
- refData.json: the time-averaged CD over the time steps (log_runUnsteady.txt)
Usage: python writeRefData.py
"""

import argparse
import gzip
import json
import os
import re
import numpy as np

case = "unsteadyJSTRef/average"
parser = argparse.ArgumentParser()
parser.add_argument("--start-time", type=float, default=0.5, help="Average samples strictly after this restart time (s)")
tStart = parser.parse_args().start_time


def readText(path):
    """Return the text of an OpenFOAM file, which may be gzip compressed (path or path.gz)."""
    if os.path.exists(path):
        return open(path).read()
    return gzip.open(path + ".gz", "rt").read()


def times(case):
    """Return the names of the time directories of a case with t > tStart, sorted by time."""
    out = []
    for d in os.listdir(case):
        try:
            if float(d) > tStart + 1e-9:
                out.append((float(d), d))
        except ValueError:
            pass
    return [d for _, d in sorted(out)]


def readInternal(path):
    """
    Return the nonuniform internalField of an OpenFOAM field file as an array (nCells) or (nCells, 3).
    Example: readInternal("unsteadyJSTRef/average/0.01/U")
    """
    text = readText(path)
    m = re.search(r"internalField\s+nonuniform\s+List<\w+>\s*\n?(\d+)\s*\n?\(\s*(.*?)\n\)\s*;", text, re.S)
    body = m.group(2).replace("(", " ").replace(")", " ")
    vals = np.array(body.split(), dtype=float)
    n = int(m.group(1))
    return vals.reshape(n, -1) if vals.size > n else vals


def writeData(name, mean):
    """
    Write 0/<name>Data and 0.orig/<name>Data from the template 0.orig/<name>, with the internalField mean.
    The boundary values are only placeholders: the variance function uses the cell values.
    Example: writeData("U", UMean)
    """
    template = readText(os.path.join("0.orig", name))
    data = template.replace("object      %s;" % name, "object      %sData;" % name)
    if mean.ndim == 2:
        rows = "\n".join("(%.12g %.12g %.12g)" % tuple(v) for v in mean)
        field = "internalField   nonuniform List<vector>\n%d\n(\n%s\n)\n;" % (len(mean), rows)
    else:
        rows = "\n".join("%.12g" % v for v in mean)
        field = "internalField   nonuniform List<scalar>\n%d\n(\n%s\n)\n;" % (len(mean), rows)
    data = re.sub(r"internalField\s+uniform[^;]*;", lambda _: field, data, count=1)
    # boundary types without the flow BC inputs: fixed placeholders on the cylinder and far field
    value = "uniform (0 0 0)" if name == "U" else "uniform 0"
    for patch in ("cylinder", "inout"):
        data = re.sub(r"(\n    %s\n    \{)[^}]*\}" % patch, r"\1\n        type            calculated;\n        value           %s;\n    }" % value, data)
    for folder in ("0", "0.orig"):
        with open(os.path.join(folder, name + "Data"), "w") as f:
            f.write(data)


def meanCD(log):
    """Return the mean CD over the time steps t > tStart of a DARhoJSTFoam unsteady log and the first and last step times."""
    t, cd = [], []
    tNow = None
    for line in open(log):
        m = re.match(r"^Time = (\S+)", line)
        if m:
            tNow = float(m.group(1))
        elif line.startswith("CD:") and tNow and tNow > tStart + 1e-9:
            t.append(tNow)
            cd.append(float(line.split()[1]))
    return float(np.mean(cd)), t[0], t[-1]


# time averages of the written fields (equally spaced in time)
tNames = times(case)
UMean = np.mean([readInternal(os.path.join(case, d, "U"))[:, :3] for d in tNames], axis=0)
pMean = np.mean([readInternal(os.path.join(case, d, "p")) for d in tNames], axis=0)
writeData("U", UMean)
writeData("p", pMean)
cd, t0, t1 = meanCD(os.path.join(case, "log_runUnsteady.txt"))
json.dump({"CD": cd, "averagingWindow": [t0, t1], "nFieldSamples": len(tNames)}, open("refData.json", "w"), indent=2)
print("Mean fields of %d times (%s to %s), mean CD = %.6f over t = [%g, %g] (after the restart)" % (len(tNames), tNames[0], tNames[-1], cd, t0, t1))
