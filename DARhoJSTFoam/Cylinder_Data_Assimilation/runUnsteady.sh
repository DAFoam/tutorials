#!/bin/bash
# Run the URANS reference with DARhoJSTFoam unsteady (unsteadyRef.py, Re = 1e5, dt = 5e-4 s) in unsteadyJSTRef/, then write
# the time-averaged U and p (UData, pData) and the mean CD (refData.json) for the field inversion (runScript.py):
#   develop: 0 -> 0.4 s (800 steps) from the uniform flow with a 20% cross flow kick; writes 0.4 with the old time level
#   average: restart from the 0.4 s fields (BDF2 from the first step), 1.0 s more (2000 steps), fields every 10 steps;
#            writeRefData.py averages the second half (developed shedding)
# Run: ./runUnsteady.sh (in the OpenFOAM/DAFoam environment)

set -e

if [ -z "$WM_PROJECT" ]; then
  echo "OpenFOAM environment not found, forgot to source the OpenFOAM bashrc?"
  exit 1
fi

NP=${NP:-8}
developEnd=0.4
developInterval=800
averageEnd=1.0
averageInterval=10
averageStart=0.5
if [[ ${DAFOAM_API_TEST:-0} == 1 ]]; then
  # At dt=0.0005, take two steps per stage and average both post-restart samples.
  developEnd=0.001
  developInterval=2
  averageEnd=0.001
  averageInterval=1
  averageStart=0
fi

# Develop the flow and reconstruct the final time for the restart.
d=unsteadyJSTRef/develop
rm -rf $d && mkdir -p $d
cp -r 0.orig $d/0
rm -f $d/0/*Data
cp -r constant system unsteadyRef.py $d/
(cd $d && mpirun -np $NP python unsteadyRef.py -endTime "$developEnd" -writeInterval "$developInterval" > log_runUnsteady.txt 2>&1 \
  && reconstructPar -latestTime > log_reconstructPar.txt 2>&1)

# Restart from the developed fields and write snapshots for averaging.
d=unsteadyJSTRef/average
rm -rf $d && mkdir -p $d
cp -r "unsteadyJSTRef/develop/$developEnd" $d/0
rm -rf $d/0/uniform
cp -r constant system unsteadyRef.py $d/
(cd $d && mpirun -np $NP python unsteadyRef.py -restart -endTime "$averageEnd" -writeInterval "$averageInterval" > log_runUnsteady.txt 2>&1 \
  && reconstructPar -fields '(U p)' > log_reconstructPar.txt 2>&1)

python writeRefData.py --start-time "$averageStart"
