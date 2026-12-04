#!/usr/bin/env python
"""
Compare the steady U and p of the field inversion with the time-averaged URANS reference (0/UData, 0/pData):
reference, baseline (fvSource = 0) and the field inversion result. Plots Ux/U0 and Cp = (p - p0)/(0.5*rho0*U0^2)
near the cylinder and the wake centerline Ux/U0 to compareFields.png, and prints the rms errors wrt the reference.
Needs the reconstructed U and p of the two times and the cell centres:
  reconstructPar -time '<baseline>,<latest>' -fields '(U p)'; postProcess -func writeCellCentres -time <latest>
Usage: python compareFields.py [-baseline 0.0001] [-latest 0.001]
"""

import argparse
import gzip
import os
import re
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri

parser = argparse.ArgumentParser()
# DAFoam writes the fields of each optimization iteration as time 0.0001*(iteration + 1); 0.0001 is the baseline
parser.add_argument("-baseline", help="time of the baseline fields", type=str, default="0.0001")
parser.add_argument("-latest", help="time of the field inversion fields", type=str, default="0.001")
args = parser.parse_args()

U0, p0, T0 = 68.0, 101325.0, 300.0
dynP = 0.5 * p0 / (287.0 * T0) * U0 * U0


def readText(path):
    """Return the text of an OpenFOAM file, which may be gzip compressed (path or path.gz)."""
    if os.path.exists(path):
        return open(path).read()
    return gzip.open(path + ".gz", "rt").read()


def readInternal(path):
    """Return the nonuniform internalField of an OpenFOAM field file as an array (nCells) or (nCells, 3)."""
    text = readText(path)
    m = re.search(r"internalField\s+nonuniform\s+List<\w+>\s*\n?(\d+)\s*\n?\(\s*(.*?)\n\)\s*;", text, re.S)
    vals = np.array(m.group(2).replace("(", " ").replace(")", " ").split(), dtype=float)
    n = int(m.group(1))
    return vals.reshape(n, -1) if vals.size > n else vals


C = readInternal(os.path.join(args.latest, "C"))
x, y = C[:, 0], C[:, 1]
cases = [
    ("Reference (URANS mean)", readInternal("0/UData"), readInternal("0/pData")),
    ("Baseline (fvSource = 0)", readInternal(os.path.join(args.baseline, "U")), readInternal(os.path.join(args.baseline, "p"))),
    ("Field inversion", readInternal(os.path.join(args.latest, "U")), readInternal(os.path.join(args.latest, "p"))),
]

# rms errors wrt the reference over all the cells
Uref, pref = cases[0][1], cases[0][2]
for name, U, p in cases[1:]:
    eU = np.sqrt(np.mean(np.sum((U[:, :2] - Uref[:, :2]) ** 2, axis=1))) / U0
    eP = np.sqrt(np.mean((p - pref) ** 2)) / dynP
    print("%-24s rms |U - Uref|/U0 = %.4f, rms (p - pref)/dynP = %.4f" % (name, eU, eP))

# plot window near the cylinder (D = 1 m at the origin); triangulate the cell centres, mask the cylinder interior
sel = (x > -2.0) & (x < 8.0) & (np.abs(y) < 3.0)
tri = mtri.Triangulation(x[sel], y[sel])
xm, ym = x[sel][tri.triangles].mean(axis=1), y[sel][tri.triangles].mean(axis=1)
tri.set_mask(xm**2 + ym**2 < 0.25)

fig = plt.figure(figsize=(14, 12))
gs = fig.add_gridspec(4, 2, height_ratios=[1, 1, 1, 0.9])
levelsU = np.linspace(-0.4, 1.4, 37)
levelsP = np.linspace(-1.6, 1.0, 27)
for i, (name, U, p) in enumerate(cases):
    for j, (val, levels, label) in enumerate(((U[sel, 0] / U0, levelsU, "Ux/U0"), ((p[sel] - p0) / dynP, levelsP, "Cp"))):
        ax = fig.add_subplot(gs[i, j])
        cs = ax.tricontourf(tri, np.clip(val, levels[0], levels[-1]), levels=levels, cmap="RdBu_r", extend="both")
        ax.add_patch(plt.Circle((0, 0), 0.5, color="#888888"))
        ax.set_aspect("equal")
        ax.set_xlim(-2, 8)
        ax.set_ylim(-3, 3)
        ax.set_title("%s: %s" % (name, label), loc="left", fontsize=11)
        fig.colorbar(cs, ax=ax, shrink=0.85, ticks=levels[::6])

# wake centerline: cells closest to y = 0 behind the cylinder (the 0.125 m wake cells have centres at y = +-0.0625)
ax = fig.add_subplot(gs[3, :])
line = (np.abs(y) < 0.07) & (x > 0.5) & (x < 10.0)
order = np.argsort(x[line])
for (name, U, p), color, ls in zip(cases, ("#222222", "#f47230", "#257de0"), ("-", "--", "-")):
    ax.plot(x[line][order], U[line, 0][order] / U0, color=color, ls=ls, lw=2, label=name)
ax.axhline(0, color="#bbbbbb", lw=0.8)
ax.set_xlabel("x/D (wake centerline, y = 0)")
ax.set_ylabel("Ux/U0")
ax.set_title("Wake centerline velocity", loc="left", fontsize=11)
ax.legend(frameon=False)
ax.grid(color="#e5e5e5", lw=0.8)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
fig.suptitle("Cylinder, Re = 1e5, Mach 0.2, SA: steady field inversion vs. time-averaged DARhoJSTFoam URANS", x=0.01, ha="left")
fig.tight_layout()
fig.savefig("compareFields.png", dpi=130)
