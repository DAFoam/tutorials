#!/usr/bin/env python
"""Sample the S809 contour with PreFoil and extrude a volume mesh with pyHyp."""

import numpy as np
from prefoil import Airfoil, sampling
from prefoil.utils.io_utils import readCoordFile
from pyhyp import pyHyp


# Match the Airfoil_Opt mesh inputs (lengths in chords).
profile_file = "profiles/S809.dat"
surface_points = 400
span = 0.01
N = 72
s0 = 1.0e-5
march_distance = 30.0

# Read the single ordered contour in the same format as Airfoil_Opt.
airfoil = Airfoil(readCoordFile(profile_file))
airfoil.roundTE()
airfoil.getSampledPts(surface_points, spacingFunc=sampling.cosine)
airfoil.writeCoords("surfaceMesh", file_format="plot3d")

# Rotate the profile into x-z and reverse the span to preserve block handedness.
with open("surfaceMesh.xyz") as stream:
    header = stream.readline() + stream.readline()
    coords = np.fromstring(stream.read(), sep=" ").reshape(3, -1)
coords = np.vstack((coords[0], span * (1.0 - coords[2]), coords[1]))
with open("surfaceMesh.xyz", "w") as stream:
    stream.write(header)
    np.savetxt(stream, coords.ravel(), fmt="%.16g")

# Extrude the rounded surface with one cell between the spanwise symmetry planes.
mesh = pyHyp(options={
    "inputFile": "surfaceMesh.xyz",
    "BC": {1: {"jLow": "ySymm", "jHigh": "ySymm"}},
    "outerFaceBC": "farfield",
    "N": N,
    "s0": s0,
    "marchDist": march_distance,
})
mesh.run()
mesh.writePlot3D("volumeMesh.xyz")
