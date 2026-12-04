#!/usr/bin/env python
"""
Unsteady (URANS) reference of the field inversion: 2D cylinder (D = 1 m, Mach 0.2, Re = 1e5, SA) with DARhoJSTFoam
(rhoJST unsteady: dual time stepping, BDF2), same JST settings as the steady case (runScript.py).
Run by runUnsteady.sh in two stages:
  develop: from the uniform flow with a 20% cross flow (an asymmetric impulsive start that kicks the shedding;
           at Re = 1e6 and 1e7 the shedding of this setup is weak or dies out, Re = 1e5 sheds strongly)
  average: restart from the developed fields (with the old time level, BDF2 from the first step) and write the
           fields every writeInterval steps for the time averages (writeRefData.py)
Run: mpirun -np 8 python runUnsteady.py [-endTime 0.4] [-writeInterval 800] [-restart] [-Re 1e5] [-crossFlow 0.2] > log_runUnsteady.txt
"""

import argparse
from mpi4py import MPI
from dafoam import PYDAFOAM

parser = argparse.ArgumentParser()
# end time (s) of this stage
parser.add_argument("-endTime", help="end time (s)", type=float, default=0.4)
# write the fields every writeInterval time steps
parser.add_argument("-writeInterval", help="write interval (time steps)", type=int, default=800)
# start from the fields in 0/ (developed shedding) instead of the uniform initial flow
parser.add_argument("-restart", help="start from the fields in 0/", action="store_true")
# initial cross flow (fraction of U0) that breaks the up-down symmetry and kicks the shedding
# Reynolds number U0*D/nu (sets thermo:mu, the freestream nuTilda scales with nu)
parser.add_argument("-Re", help="Reynolds number", type=float, default=1e5)
parser.add_argument("-crossFlow", help="initial cross flow / U0", type=float, default=0.2)
args = parser.parse_args()

U0 = 68.0
p0 = 101325.0
T0 = 300.0
# 4.5 times the freestream kinematic viscosity (3.06e-4 at Re = 1e6)
nuTilda0 = 3.06e-4 * 1e6 / args.Re
rho0 = p0 / T0 / 287.0
machInf = U0 / (1.4 * 287.0 * T0) ** 0.5
# D times the 0.1 m span
A0 = 0.1
# viscosity for the Reynolds number (overrides mu in constant/thermophysicalProperties), D = 1 m
mu0 = rho0 * U0 * 1.0 / args.Re
dynP = 0.5 * rho0 * U0 * U0

daOptions = {
    "designSurfaces": ["cylinder"],
    "solverName": "DARhoJSTFoam",
    "useAD": {"mode": "none"},
    "rhoJST": {
        # dual time stepping: 5e-4 s is about 1/70 of the shedding period (St ~ 0.3)
        "unsteady": {"active": True, "deltaT": 5e-4, "endTime": args.endTime, "writeInterval": args.writeInterval},
        # same JST settings as the steady case (runScript.py)
        "lowMach": True,
        "MachRef": machInf,
        "shockSensor": "entropy",
        "jst_coeffs": {"jst_k2": 0.25, "jst_k4": 0.0165},
        # each time step: ANK until the residual drops 1e-4 relative to the initial residual of that step
        "ANK": {
            "maxIters": 50,
            "relTol": 1e-4,
            "GMRESMaxIters": 100,
            "ASMOverlap": 2,
            "GlobalPCIters": 1,
            "LocalPCIters": 1,
            "PCFillLevel": 3,
        },
    },
    # uniform initial flow with a cross flow: breaks the up-down symmetry and kicks the shedding
    "primalInitCondition": {} if args.restart else {"U": [U0, args.crossFlow * U0, 0.0], "p": p0, "T": T0, "nuTilda": nuTilda0},
    "primalBC": {
        "nuTilda0": {"variable": "nuTilda", "patches": ["inout"], "value": [nuTilda0]},
        "useWallFunction": True,
        "thermo:mu": mu0,
    },
    "function": {
        "CD": {
            "type": "force",
            "source": "patchToFace",
            "patches": ["cylinder"],
            "directionMode": "fixedDirection",
            "direction": [1.0, 0.0, 0.0],
            "scale": 1.0 / (dynP * A0),
        },
        "CL": {
            "type": "force",
            "source": "patchToFace",
            "patches": ["cylinder"],
            "directionMode": "fixedDirection",
            "direction": [0.0, 1.0, 0.0],
            "scale": 1.0 / (dynP * A0),
        },
    },
    "normalizeStates": {"U": U0, "p": p0, "T": T0, "nuTilda": 1e-3},
    "checkMeshThreshold": {"maxAspectRatio": 10000.0},
}

DASolver = PYDAFOAM(options=daOptions, comm=MPI.COMM_WORLD)
DASolver()
