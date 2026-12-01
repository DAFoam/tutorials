#!/bin/bash
set -e
cd -- "$(dirname -- "$0")"

# Follow the tutorial confirmation convention before removing generated files.
read -r -p "Remove the generated mesh, flow fields and optimization outputs in $PWD (y/n)? " answer
case $answer in
    y|Y|yes|Yes) ;;
    *) exit 0 ;;
esac

rm -rf -- 0 constant/polyMesh processor[0-9]* postProcessing runScript*_out
# Match OpenFOAM numeric time directories, including scientific notation.
for dir in */; do
    if [[ ${dir%/} =~ ^[0-9]+([.][0-9]+)?([eE][+-]?[0-9]+)?$ ]]; then
        rm -rf -- "$dir"
    fi
done
rm -f -- FFD.xyz surfaceMesh.xyz volumeMesh.xyz logMeshGeneration.txt mphys.html OptView*.hst opt_*.txt
