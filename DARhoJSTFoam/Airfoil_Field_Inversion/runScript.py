#!/usr/bin/env python

"""S809 SA or SST field inversion with DARhoJSTFoam at 14 degrees."""

# =============================================================================
# Imports
# =============================================================================
from shutil import copyfile

import argparse
import numpy as np
from mpi4py import MPI
import openmdao.api as om
from openmdao.utils.mpi import multi_proc_exception_check
from mphys.core import Multipoint
from dafoam.mphys import DAFoamBuilder
from mphys.scenarios import ScenarioAerodynamic

# Select "SA" (Spalart-Allmaras) or "SST" (k-omega SST).
turbulence_model = "SST"

parser = argparse.ArgumentParser()
# which optimizer to use. Options are: Uno (default), IPOPT, SLSQP, and SNOPT
parser.add_argument("-optimizer", help="optimizer to use", type=str, default="Uno")
# which task to run. Options are: run_driver (default), run_model, compute_totals, check_totals
parser.add_argument("-task", help="type of run to do", type=str, default="run_driver")
args = parser.parse_args()
if turbulence_model not in ("SA", "SST"):
    raise ValueError('Set turbulence_model to "SA" or "SST".')


# Preprocessing installs the fields for both models. Only the model dictionary changes here.
comm = MPI.COMM_WORLD
with multi_proc_exception_check(comm):
    if comm.rank == 0:
        copyfile(f"constant/turbulenceProperties_{turbulence_model}", "constant/turbulenceProperties")

# =============================================================================
# Input Parameters
# =============================================================================

U0 = 68.0
p0 = 101325.0
T0 = 288.0
nuTilda0 = 4.5e-5
rho0 = p0 / T0 / 287.0
machInf = U0 / (1.4 * 287.0 * T0) ** 0.5
if turbulence_model == "SA":
    betaField = "betaFINuTilda"
else:
    betaField = "betaFIOmega"
A0 = 0.01

aoa = 14.0  # [4.0, 14.0, 20.0]
CLData = 1.0478  # [0.6035, 1.0478, 0.9219]

aoaRad = aoa * np.pi / 180.0
# Incidence rotates the freestream from +x toward +z about the spanwise axis.
flowDir = [float(np.cos(aoaRad)), 0.0, float(np.sin(aoaRad))]
normalDir = [-flowDir[2], 0.0, flowDir[0]]
inletU = [U0 * component for component in flowDir]

# Input parameters for DAFoam
daOptions = {
    "designSurfaces": ["wing"],
    "solverName": "DARhoJSTFoam",
    # Scale JST acoustic dissipation and VLR time stepping with the S809 freestream Mach.
    "rhoJST": {
        "lowMach": True,
        "MachRef": machInf,
        # Damp thermal oscillations on the separated S809 mesh.
        "shockSensor": "entropy",
        "jst_coeffs": {"jst_k2": 0.25, "jst_k4": 0.0165},
        "ANK": {
            "maxIters": 500,
            "relTol": 1e-7,
            "turbDecoupledIters": 100,
            "turbDecoupledTol": 1e-3,
            "GMRESMaxIters": 100,
            "ASMOverlap": 2,
            "GlobalPCIters": 1,
            "LocalPCIters": 1,
            "PCFillLevel": 3,
            # Use the exact JST operator below 1e-5 relative residual. Otherwise the
            # frozen-sensor Newton direction fails the line search near convergence,
            # e.g., when the next beta field is solved from the previous flow.
            "secondOrdSwitchTol": 1e-5,
        },
        "NK": {
            "active": False,
        },
    },
    "primalInitCondition": {
        "U": inletU,
        "p": p0,
        "T": T0,
        "nuTilda": nuTilda0,
    },
    "primalBC": {
        "U0": {"variable": "U", "patches": ["inout"], "value": inletU},
        "p0": {"variable": "p", "patches": ["inout"], "value": [p0]},
        "T0": {"variable": "T", "patches": ["inout"], "value": [T0]},

        "nuTilda0": {"variable": "nuTilda", "patches": ["inout"], "value": [nuTilda0]},
        "k0": {"variable": "k", "patches": ["inout"], "value": [0.2]},
        "omega0": {"variable": "omega", "patches": ["inout"], "value": [1000.0]},
        "useWallFunction": False,
    },
    "function": {
        "CLError": {
            "type": "force",
            "source": "patchToFace",
            "patches": ["wing"],
            "directionMode": "fixedDirection",
            "direction": normalDir,
            "scale": 1.0 / (0.5 * U0 * U0 * A0 * rho0),
            "calcRefVar": True,
            "ref": [CLData],
        },
        "betaVar": {
            "type": "variance",
            "source": "allCells",
            "scale": 1.0,
            "mode": "field",
            "varName": betaField,
            "varType": "scalar",
            "timeDependentRefData": False,
        },
        "CD": {
            "type": "force",
            "source": "patchToFace",
            "patches": ["wing"],
            "directionMode": "fixedDirection",
            "direction": flowDir,
            "scale": 1.0 / (0.5 * U0 * U0 * A0 * rho0),
        },
        "CL": {
            "type": "force",
            "source": "patchToFace",
            "patches": ["wing"],
            "directionMode": "fixedDirection",
            "direction": normalDir,
            "scale": 1.0 / (0.5 * U0 * U0 * A0 * rho0),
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
    "normalizeStates": {
        "U": U0,
        "p": p0,
        "T": T0,
        "nuTilda": 1e-3,
        "k": 0.2,
        "omega": 1000.0,
    },
    "checkMeshThreshold": {"maxAspectRatio": 10000.0},
    "inputInfo": {
        "beta": {
            "type": "field",
            "fieldName": betaField,
            "fieldType": "scalar",
            "distributed": False,
            "components": ["solver", "function"],
        },
    },
}


# Top class to setup the optimization problem
class Top(Multipoint):
    def setup(self):

        # create the builder to initialize the DASolvers
        dafoam_builder = DAFoamBuilder(options=daOptions, mesh_options=None, scenario="aerodynamic")
        dafoam_builder.initialize(self.comm)
        # The replicated beta vector has one entry per cell across all MPI ranks.
        self.nCells = dafoam_builder.get_solver().solver.getInputSize("beta", "field")

        # add the design variable component to keep the top level design variables
        self.add_subsystem("dvs", om.IndepVarComp(), promotes=["*"])

        # add a scenario (flow condition) for optimization, we pass the builder
        # to the scenario to actually run the flow and adjoint
        self.mphys_add_scenario("scenario1", ScenarioAerodynamic(aero_builder=dafoam_builder))

        # Combine the two scalar objectives computed by DAFoam.
        self.add_subsystem("obj", om.ExecComp("val=error+regulation"))

    def configure(self):
        # add the design variables to the dvs component's output
        self.dvs.add_output("beta", val=np.ones(self.nCells), distributed=False)
        self.connect("beta", "scenario1.beta")

        # define the design variables to the top level
        # Scale the cellwise variables so the initial L-BFGS step resolves the small field gradients.
        self.add_design_var("beta", lower=-5.0, upper=10.0, scaler=1.0)

        # add objective and constraints to the top level
        # we can connect any function in daOption to obj's terms
        self.connect("scenario1.aero_post.CLError", "obj.error")
        self.connect("scenario1.aero_post.betaVar", "obj.regulation")
        self.add_objective("obj.val", scaler=1.0)


# OpenMDAO setup
prob = om.Problem()
prob.model = Top()

if args.task == "run_driver":
    # use pyoptsparse to setup optimization
    prob.driver = om.pyOptSparseDriver()
    prob.driver.options["optimizer"] = args.optimizer
    # options for optimizers
    if args.optimizer == "SNOPT":
        prob.driver.opt_settings = {
            "Major feasibility tolerance": 1.0e-6,
            "Major optimality tolerance": 1.0e-6,
            "Minor feasibility tolerance": 1.0e-6,
            "Verify level": -1,
            "Function precision": 1.0e-6,
            "Major iterations limit": 200,
            "Linesearch tolerance": 0.999,
            "Hessian updates": 200,
            "Nonderivative linesearch": None,
            "Print file": "opt_SNOPT_print.txt",
            "Summary file": "opt_SNOPT_summary.txt",
        }
    elif args.optimizer == "Uno":
        prob.driver.opt_settings = {
            # interior point + filter line search with L-BFGS: no QP subproblem, so it scales to the
            # cellwise beta variables (filtersqp solves a dense-workspace BQPD QP over all variables)
            "preset": "ipopt",
            "hessian_model": "LBFGS",
            "quasi_newton_memory_size": 20,
            # the default initial barrier parameter (0.1) on the bounded beta variables outweighs the objective
            # (~1e-2) and pushes beta to the middle of its bounds, start with a small one (as IPOPT's adaptive mu)
            "barrier_initial_parameter": 1e-9,
            "max_iterations": 100,
            "primal_tolerance": 1e-5,
            "loose_primal_tolerance": 1e-4,
            "dual_tolerance": 1e-5,
            "loose_dual_tolerance": 1e-4,
            "logger": "INFO",
            "logger_stream": f"opt_Uno.txt",
        }
    elif args.optimizer == "IPOPT":
        prob.driver.opt_settings = {
            "tol": 1.0e-5,
            "constr_viol_tol": 1.0e-5,
            "max_iter": 100,
            "print_level": 5,
            "output_file": "opt_IPOPT.txt",
            "mu_strategy": "adaptive",
            "limited_memory_max_history": 10,
            "nlp_scaling_method": "none",
            "alpha_for_y": "full",
            "recalc_y": "yes",
        }
    elif args.optimizer == "SLSQP":
        prob.driver.opt_settings = {
            "ACC": 1.0e-5,
            "MAXIT": 100,
            "IFILE": "opt_SLSQP.txt",
        }
    else:
        print("optimizer arg not valid!")
        exit(1)

    prob.driver.options["debug_print"] = ["nl_cons", "objs", "desvars"]
    prob.driver.options["print_opt_prob"] = True
    prob.driver.options["hist_file"] = f"OptView.hst"

prob.setup(mode="rev")
om.n2(prob, show_browser=False, outfile="mphys.html")

if args.task == "run_driver":
    # run the optimization
    prob.run_driver()
elif args.task == "run_model":
    # just run the primal once
    prob.run_model()
elif args.task == "compute_totals":
    # just run the primal and adjoint once
    prob.run_model()
    totals = prob.compute_totals()
    if MPI.COMM_WORLD.rank == 0:
        print(totals)
elif args.task == "check_totals":
    # verify the total derivatives against the finite-difference
    prob.run_model()
    prob.check_totals(compact_print=False, step=1e-3, form="central", step_calc="abs")
else:
    print("task arg not found!")
    exit(1)
