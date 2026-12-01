#!/usr/bin/env python
"""Generate the NACA0012 surface and FFD with PreFoil and extrude the grid with pyHyp."""

import numpy as np
from prefoil import Airfoil, sampling
from prefoil.utils.io_utils import readCoordFile
from pyhyp import pyHyp


# Mesh and FFD inputs (lengths in chords).
profile_file = "profiles/NACA0012.dat"
surface_points = 400       # PreFoil cosine sampling around the rounded airfoil
span = 0.01                # one spanwise cell in y
N = 72                     # pyHyp grid points in the wall-normal direction
s0 = 1.0e-5               # first wall-normal spacing
march_distance = 30.0      # distance from the wall to the far field
ffd_stations = 5           # chordwise control points
ffd_margin = 0.01          # clearance around the airfoil

airfoil = Airfoil(readCoordFile(profile_file))
airfoil.roundTE()
airfoil.getSampledPts(surface_points, spacingFunc=sampling.cosine)
airfoil.writeCoords("surfaceMesh", file_format="plot3d")
airfoil.generateFFD(ffd_stations, "FFD", fitted=False, xmargin=ffd_margin, ymarginu=ffd_margin, ymarginl=ffd_margin)

# Rotate both PreFoil blocks into x-streamwise, y-spanwise, z-vertical coordinates.
# Reversing the span direction preserves the right-handed block orientation.
for filename in ("surfaceMesh.xyz", "FFD.xyz"):
    with open(filename) as stream:
        header = stream.readline() + stream.readline()
        coords = np.fromstring(stream.read(), sep=" ").reshape(3, -1)
    coords = np.vstack((coords[0], span * (1.0 - coords[2]), coords[1]))
    with open(filename, "w") as stream:
        stream.write(header)
        np.savetxt(stream, coords.ravel(), fmt="%.16g")

# Extrude the PreFoil surface to the far field with one cell across the span.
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
