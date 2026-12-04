#!/bin/bash
# Generate the 2D cylinder mesh with snappyHexMesh and set up the case (the unsteady reference, runUnsteady.sh,
# copies the mesh and 0.orig): 0.5 m background cells, refined to 0.125 m in the near wake and 0.031 m near the
# cylinder (wall layers on the cylinder), then extruded to one 0.1 m cell in z

set -e

if [ -z "$WM_PROJECT" ]; then
  echo "OpenFOAM environment not found, forgot to source the OpenFOAM bashrc?"
  exit 1
fi

# mesh
echo "Generating mesh.."
blockMesh > log_meshGeneration.txt 2>&1
snappyHexMesh -overwrite >> log_meshGeneration.txt 2>&1
extrudeMesh >> log_meshGeneration.txt 2>&1
# snappyHexMesh refinement data of the 3D mesh, not valid for the extruded mesh
rm -f constant/polyMesh/{cellLevel,pointLevel,level0Edge,surfaceIndex}*
renumberMesh -overwrite >> log_meshGeneration.txt 2>&1
checkMesh > log_checkMesh.txt 2>&1
echo "Generating mesh.. Done!"

# steady case: initial and boundary conditions
rm -rf 0
cp -r 0.orig 0

# Generate the mean U, p and CD targets required by runScript.py.
./runUnsteady.sh
