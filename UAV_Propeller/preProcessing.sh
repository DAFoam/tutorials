#!/bin/bash

# Check if the OpenFOAM enviroments are loaded
if [ -z "$WM_PROJECT" ]; then
  echo "OpenFOAM environment not found, forgot to source the OpenFOAM bashrc?"
  exit
fi

if [ ! -d constant/polyMesh ]; then
  wget -nc https://github.com/dafoam/files/releases/download/v1.0.0/polyMesh_UAV_Propeller.tar || exit 1
  tar -xf polyMesh_UAV_Propeller.tar -C constant || exit 1
fi

# The coupled drivers read the extracted structural mesh during setup.
if [ ! -f StructMesh.bdf ]; then
  wget -nc https://github.com/dafoam/files/releases/download/v1.0.0/StructMesh.bdf.tar.gz || exit 1
  tar -xf StructMesh.bdf.tar.gz || exit 1
fi


echo "Generating mesh.. Done!"

# copy initial and boundary condition files
cp -r 0.orig 0
