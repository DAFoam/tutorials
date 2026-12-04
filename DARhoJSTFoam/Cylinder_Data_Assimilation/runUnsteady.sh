#!/bin/bash
# Run the URANS reference with DARhoJSTFoam unsteady (runUnsteady.py, Re = 1e5, dt = 5e-4 s) in unsteadyJSTRef/, then write
# the time-averaged U and p (UData, pData) and the mean CD (refData.json) for the field inversion (runScript.py):
#   develop: 0 -> 0.4 s (800 steps) from the uniform flow with a 20% cross flow kick; writes 0.4 with the old time level
#   average: restart from the 0.4 s fields (BDF2 from the first step), 1.0 s more (2000 steps), fields every 10 steps;
#            writeRefData.py averages the second half (developed shedding)
# Run: ./runUnsteady.sh (in the OpenFOAM/DAFoam environment)

if [ -z "$WM_PROJECT" ]; then
  echo "OpenFOAM environment not found, forgot to source the OpenFOAM bashrc?"
  exit
fi

NP=${NP:-8}

# develop: uniform flow (0.orig without the reference data) -> 0.4 s
d=unsteadyJSTRef/develop
rm -rf $d && mkdir -p $d
cp -r 0.orig $d/0
rm -f $d/0/*Data
cp -r constant system runUnsteady.py $d/
(cd $d && mpirun -np $NP python runUnsteady.py -endTime 0.4 -writeInterval 800 > log_runUnsteady.txt 2>&1 \
  && reconstructPar -latestTime > log_reconstructPar.txt 2>&1)

# average: restart from the 0.4 s fields, write the fields every 10 steps
d=unsteadyJSTRef/average
rm -rf $d && mkdir -p $d
cp -r unsteadyJSTRef/develop/0.4 $d/0
rm -rf $d/0/uniform
cp -r constant system runUnsteady.py $d/
(cd $d && mpirun -np $NP python runUnsteady.py -restart -endTime 1.0 -writeInterval 10 > log_runUnsteady.txt 2>&1 \
  && reconstructPar -fields '(U p)' > log_reconstructPar.txt 2>&1)

python writeRefData.py
