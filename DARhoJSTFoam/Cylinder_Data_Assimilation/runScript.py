#!/usr/bin/env python
"""
Data assimilation for the 2D cylinder (D = 1 m, Mach 0.2, Re = 1e5, SA) with DARhoJSTFoam.
The steady flow solves for the time-averaged URANS flow (DARhoJSTFoam unsteady, see runUnsteady.sh):
a cellwise momentum source fvSource (x and y components) is optimized so that the steady U and p
fields and CD match the time-averaged UData, pData and the mean CD (refData.json).
Run: preProcessing.sh, runUnsteady.sh, then mpirun -np 8 python runScript.py [-maxIter 100]
Tasks: run_driver (default, optimization), run_model (primal with fvSource = 0), compute_totals,
check_totals (adjoint vs. central finite differences of the objective for the 20 fvSource design variables
of checkDVs.json, written by selectCheckDVs.py, at fvSource = 0)
"""

import argparse
import json
import numpy as np
from mpi4py import MPI
import openmdao.api as om
from mphys.core import Multipoint
from dafoam.mphys import DAFoamBuilder
from mphys.scenarios import ScenarioAerodynamic

parser = argparse.ArgumentParser()
# which optimizer to use. Options are: Uno (default), IPOPT, SNOPT
parser.add_argument("-optimizer", help="optimizer to use", type=str, default="Uno")
# which task to run. Options are: run_driver (default), run_model, compute_totals, check_totals
parser.add_argument("-task", help="type of run to do", type=str, default="run_driver")
# max number of optimization iterations
parser.add_argument("-maxIter", help="max optimization iterations", type=int, default=100)
args = parser.parse_args()

# =============================================================================
# Input Parameters
# =============================================================================
U0 = 68.0
p0 = 101325.0
T0 = 300.0
nuTilda0 = 3.06e-3
rho0 = p0 / T0 / 287.0
machInf = U0 / (1.4 * 287.0 * T0) ** 0.5
# D times the 0.1 m span
A0 = 0.1
dynP = 0.5 * rho0 * U0 * U0
# time-averaged CD of the URANS reference (writeRefData.py)
CDData = json.load(open("refData.json"))["CD"]
# number of cells (10148, snappyHexMesh mesh of preProcessing.sh) for the mean-square field errors
nCells = 10148
# weights of the field errors. The U field matters most: at the baseline (fvSource = 0, Re = 1e5) these give
# UVar ~ 0.20, pVar ~ 0.005, and CDError ~ 0.003, so the U error dominates the objective
UWeight = 1e6
pWeight = 1e4

# Input parameters for DAFoam
daOptions = {
    "designSurfaces": ["cylinder"],
    "solverName": "DARhoJSTFoam",
    # primal only runs do not need AD
    "useAD": {"mode": "none" if args.task == "run_model" else "reverse"},
    "rhoJST": {
        # local low Mach scaling, bounded below by the freestream Mach number
        "lowMach": True,
        "MachRef": machInf,
        "shockSensor": "entropy",
        "jst_coeffs": {"jst_k2": 0.25, "jst_k4": 0.0165},
        "ANK": {
            # 400: large fvSource updates of the optimizer need more ANK iterations.
            # relTol 1e-6: ANK only (no NK)
            "maxIters": 400,
            "relTol": 1e-6,
            "turbDecoupledIters": 100,
            "turbDecoupledTol": 1e-3,
            "GMRESMaxIters": 100,
            "ASMOverlap": 2,
            "GlobalPCIters": 1,
            "LocalPCIters": 1,
            "PCFillLevel": 3,
            # exact JST operator below 1e-2 relative residual: near convergence the approximate operator gives
            # directions that fail the line search (baseline stalls at 5e-4 with 1e-4)
            "secondOrdSwitchTol": 1e-2,
        },
        # NK off: ANK converges the primal alone
        "NK": {
            "active": False,
            "maxIters": 100,
            "relTol": 1e-8,
        },
    },
    "primalBC": {"useWallFunction": True},
    "function": {
        # mean-square errors of the steady fields wrt the time-averaged URANS fields, normalized by U0^2 and dynP^2
        # and weighted by UWeight and pWeight
        "UVar": {
            "type": "variance",
            "source": "allCells",
            "scale": UWeight / (nCells * U0 * U0),
            "mode": "field",
            "varName": "U",
            "varType": "vector",
            "indices": [0, 1],
            "timeDependentRefData": False,
        },
        "pVar": {
            "type": "variance",
            "source": "allCells",
            "scale": pWeight / (nCells * dynP * dynP),
            "mode": "field",
            "varName": "p",
            "varType": "scalar",
            "timeDependentRefData": False,
        },
        # squared error of CD wrt the time-averaged URANS CD
        "CDError": {
            "type": "force",
            "source": "patchToFace",
            "patches": ["cylinder"],
            "directionMode": "fixedDirection",
            "direction": [1.0, 0.0, 0.0],
            "scale": 1.0 / (dynP * A0),
            "calcRefVar": True,
            "ref": [CDData],
        },
        "CD": {
            "type": "force",
            "source": "patchToFace",
            "patches": ["cylinder"],
            "directionMode": "fixedDirection",
            "direction": [1.0, 0.0, 0.0],
            "scale": 1.0 / (dynP * A0),
        },
    },
    "adjStateOrdering": "cell",
    "adjEqnOption": {
        "gmresRelTol": 1.0e-6,
        "globalPCIters": 1,
        "asmOverlap": 2,
        "localPCIters": 1,
        "pcFillLevel": 3,
        "jacMatReOrdering": "natural",
        "gmresMaxIters": 3000,
        "gmresRestart": 3000,
    },
    "normalizeStates": {"U": U0, "p": p0, "T": T0, "nuTilda": 1e-3},
    "checkMeshThreshold": {"maxAspectRatio": 10000.0},
    "inputInfo": {
        # cellwise momentum source, x and y components
        "fvSource": {
            "type": "field",
            "fieldName": "fvSource",
            "fieldType": "vector",
            "indices": [0, 1],
            "distributed": False,
            "components": ["solver", "function"],
        },
    },
}


# gradient check: the finite differences need a primal far more converged than the optimization, so NK converges
# each primal to 1e-10 after ANK (1e-6)
if args.task == "check_totals":
    daOptions["rhoJST"]["NK"] = {"active": True, "maxIters": 100, "relTol": 1e-10}


# Top class to setup the optimization problem
class Top(Multipoint):
    def setup(self):

        # create the builder to initialize the DASolvers
        dafoam_builder = DAFoamBuilder(options=daOptions, mesh_options=None, scenario="aerodynamic")
        dafoam_builder.initialize(self.comm)

        # number of design variables: 2 components per cell, replicated on all ranks
        self.nFvSource = dafoam_builder.get_solver().solver.getInputSize("fvSource", "field")

        # add the design variable component to keep the top level design variables
        self.add_subsystem("dvs", om.IndepVarComp(), promotes=["*"])

        # add a scenario (flow condition) for optimization
        self.mphys_add_scenario("scenario1", ScenarioAerodynamic(aero_builder=dafoam_builder))

        # objective: field errors plus the CD error
        self.add_subsystem("obj", om.ExecComp("val=UVar+pVar+CDError"))

    def configure(self):

        # fvSource starts from zero (the steady flow without a correction)
        self.dvs.add_output("fvSource", val=np.zeros(self.nFvSource), distributed=False)
        self.connect("fvSource", "scenario1.fvSource")

        # fvSource is a force per unit volume, rho0*U0^2/D ~ 5e3 N/m^3. The first quasi-Newton step in fvSource scales
        # as 1/scaler^2: 3.16e-3 makes it 10 times smaller than 1e-3 (large trial steps give fvSource fields without a
        # steady solution, i.e., failed primal solutions)
        self.add_design_var("fvSource", lower=-1e5, upper=1e5, scaler=3.16e-3)

        self.connect("scenario1.aero_post.UVar", "obj.UVar")
        self.connect("scenario1.aero_post.pVar", "obj.pVar")
        self.connect("scenario1.aero_post.CDError", "obj.CDError")
        self.add_objective("obj.val", scaler=1.0)


# OpenMDAO setup
prob = om.Problem()
prob.model = Top()

if args.task == "run_driver":
    prob.driver = om.pyOptSparseDriver()
    prob.driver.options["optimizer"] = args.optimizer
    if args.optimizer == "Uno":
        prob.driver.opt_settings = {
            # interior point + L-BFGS, suited to the many cellwise variables (see Airfoil_Field_Inversion)
            "preset": "ipopt",
            "hessian_model": "LBFGS",
            "quasi_newton_memory_size": 20,
            "barrier_initial_parameter": 1e-9,
            "max_iterations": args.maxIter,
            "primal_tolerance": 1e-6,
            "loose_primal_tolerance": 1e-5,
            "dual_tolerance": 1e-6,
            "loose_dual_tolerance": 1e-5,
            "logger": "INFO",
            "logger_stream": "opt_Uno.txt",
        }
    elif args.optimizer == "IPOPT":
        prob.driver.opt_settings = {
            "tol": 1.0e-6,
            "max_iter": args.maxIter,
            "output_file": "opt_IPOPT.txt",
            "mu_strategy": "adaptive",
            "limited_memory_max_history": 20,
            "nlp_scaling_method": "none",
            "alpha_for_y": "full",
            "recalc_y": "yes",
        }
    elif args.optimizer == "SNOPT":
        prob.driver.opt_settings = {
            "Major feasibility tolerance": 1.0e-6,
            "Major optimality tolerance": 1.0e-6,
            "Major iterations limit": args.maxIter,
            "Hessian updates": 100,
            "Print file": "opt_SNOPT_print.txt",
            "Summary file": "opt_SNOPT_summary.txt",
        }
    else:
        print("optimizer arg not valid!")
        exit(1)
    prob.driver.options["debug_print"] = ["objs"]
    prob.driver.hist_file = "OptView.hst"

prob.setup(mode="rev")

if args.task == "run_driver":
    prob.run_driver()
elif args.task == "run_model":
    prob.run_model()
elif args.task == "compute_totals":
    prob.run_model()
    totals = prob.compute_totals()
    if MPI.COMM_WORLD.rank == 0:
        print({k: np.linalg.norm(v) for k, v in totals.items()})
elif args.task == "check_totals":
    # adjoint gradient of the objective wrt fvSource (physical units) at fvSource = 0
    dvs = json.load(open("checkDVs.json"))
    prob.run_model()
    f0 = float(prob.get_val("obj.val")[0])
    grad = prob.compute_totals(of=["obj.val"], wrt=["fvSource"])[("obj.val", "fvSource")][0]
    # central finite differences, step h such that |grad*h| ~ 1e-4*f0 (bounded to 1 ... 1000 N/m^3)
    x0 = prob.get_val("fvSource").copy()
    rows = []
    for dv in dvs:
        i = dv["index"]
        h = min(max(1e-4 * abs(f0) / max(abs(grad[i]), 1e-30), 1.0), 1000.0)
        f = []
        for sign in (1.0, -1.0):
            x = x0.copy()
            x[i] += sign * h
            prob.set_val("fvSource", x)
            prob.run_model()
            f.append(float(prob.get_val("obj.val")[0]))
        fd = (f[0] - f[1]) / (2.0 * h)
        rows.append((dv["name"], i, h, grad[i], fd))
        if MPI.COMM_WORLD.rank == 0:
            print("check_totals: %-30s DV %6d h %9.3e adjoint % .6e FD % .6e rel. error %.2e"
                  % (dv["name"], i, h, grad[i], fd, abs(grad[i] - fd) / max(abs(fd), 1e-30)), flush=True)
    prob.set_val("fvSource", x0)
    if MPI.COMM_WORLD.rank == 0:
        print("\ncheck_totals summary (obj = %.10f at fvSource = 0)" % f0)
        print("%-30s %7s %10s %14s %14s %10s" % ("point", "DV", "h", "adjoint", "central FD", "rel. err"))
        for name, i, h, a, fd in rows:
            print("%-30s %7d %10.3e % 14.6e % 14.6e %10.2e" % (name, i, h, a, fd, abs(a - fd) / max(abs(fd), 1e-30)))
else:
    print("task arg not found!")
    exit(1)
