#!/usr/bin/env bash

if [ -z "$WM_PROJECT" ]; then
  echo "OpenFOAM environment not found, forgot to source the OpenFOAM bashrc?"
  exit 1
fi

# Use the configured spin-up end time for both turbulence-model restarts.
spinupEnd=$(foamDictionary system/controlDict_spinup -entry endTime -value) || exit 1
# spin up SST
cp constant/turbulenceProperties_SST constant/turbulenceProperties
cp system/controlDict_spinup system/controlDict
rm -rf 0
cp -rf 0_orig 0
mpirun -np 2 python runPrimal.py
reconstructPar 
rm -rf "$spinupEnd/polyMesh" "$spinupEnd/uniform"
cp 0_orig/betaFINuTildaData "$spinupEnd/"
mv "$spinupEnd" 0_SST
rm -rf processor*
# spin up SA
cp constant/turbulenceProperties_SA constant/turbulenceProperties
cp system/controlDict_spinup system/controlDict
rm -rf 0
cp -rf 0_orig 0
mpirun -np 2 python runPrimal.py
reconstructPar 
rm -rf "$spinupEnd/polyMesh" "$spinupEnd/uniform"
cp 0_orig/betaFINuTildaData "$spinupEnd/"
mv "$spinupEnd" 0_SA
rm -rf processor*

# run full primal using SST as reference data
cp constant/turbulenceProperties_SST constant/turbulenceProperties
cp system/controlDict_full system/controlDict
rm -rf 0
cp -rf 0_SST 0
mpirun -np 2 python runPrimal.py 2>&1 | tee sst-ref.txt
reconstructPar 
rm -rf processor*

# rename U to UData
getFIData -refFieldName U -refFieldType vector
getFIData -refFieldName p -refFieldType scalar

rm -rf 0
cp -rf 0_SA 0

# decompose all times
#decomposePar -time '0:'

#rm -rf 0.* 1 1.*

# get ready for the SA run
cp constant/turbulenceProperties_SA constant/turbulenceProperties
