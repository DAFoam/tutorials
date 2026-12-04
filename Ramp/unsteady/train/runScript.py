#!/usr/bin/env python

# =============================================================================
# Imports
# =============================================================================
import argparse
import numpy as np
from mpi4py import MPI
import json
import openmdao.api as om
from mphys.core import Multipoint
from mphys import MPhysVariables
from dafoam.mphys.mphys_dafoam import DAFoamBuilderUnsteady

np.set_printoptions(precision=8, threshold=10000)

# =============================================================================
# Input Parameters
# =============================================================================
parser = argparse.ArgumentParser()
# which optimizer to use. Options are: IPOPT (default), SLSQP, and SNOPT
parser.add_argument("-optimizer", help="optimizer to use", type=str, default="Uno")
# which task to run. Options are: run_driver (default), run_model, compute_totals, check_totals
parser.add_argument("-task", help="type of run to do", type=str, default="run_driver")
# which case to run
parser.add_argument("-index", help="which case index to run", type=int, default=0)
args = parser.parse_args()

np.random.seed(0)

# Set the parameters for optimization
daOptions = {
    "solverName": "DAPimpleFoam",
    "unsteadyAdjoint": {
        "mode": "timeAccurate",
        "PCMatPrecomputeInterval": 50,
        "PCMatUpdateInterval": 1,
        "reduceIO": True,
    },
    "primalBC": {"useWallFunction": False},
    "printIntervalUnsteady": 1,
    "regressionModel": {
        "active": True,
        "reg_model1": {
            "modelType": "neuralNetwork",
            "inputNames": ["PoD", "VoS", "chiSA", "PSoSS"],
            "outputName": "betaFINuTilda",
            "hiddenLayerNeurons": [20, 20],
            "inputShift": [0.0, 0.0, 0.0, 0.0],
            "inputScale": [1.0, 1.0, 1.0, 1.0],
            "outputShift": 1.0,
            "outputScale": 1.0,
            "activationFunction": "tanh",
            "printInputInfo": True,
            "defaultOutputValue": 1.0,
            "outputUpperBound": 1e1,
            "outputLowerBound": -1e1,
        },
    },
    "function": {
        "pVar": {
            "type": "variance",
            "source": "patchToFace",
            "patches": ["bot"],
            "scale": 0.02,
            "mode": "surface",
            "varName": "p",
            "varType": "scalar",
            "timeDependentRefData": True,
            "timeOp": "average",
        },
        "betaVar": {
            "type": "variance",
            "source": "allCells",
            "scale": 0.01,
            "mode": "field",
            "varName": "betaFINuTilda",
            "varType": "scalar",
            "timeDependentRefData": False,
            "timeOp": "average",
        },
    },
    "adjStateOrdering": "cell",
    "adjEqnOption": {
        "gmresRelTol": 1.0e-10,
        "gmresAbsTol": 1.0e-6,
        "pcFillLevel": 1,
        "jacMatReOrdering": "rcm",
    },
    "normalizeStates": {
        "U": 10,
        "p": 50,
        "nuTilda": 1e-3,
        "phi": 1.0,
    },
    "inputInfo": {
        "reg_model1": {"type": "regressionPar", "components": ["solver", "function"]},
    },
    "unsteadyCompOutput": {
        "obj": ["pVar", "betaVar"],
    },
    "decomposeParDict": {"args": ["-time", "0:"],}
}


class Top(Multipoint):
    def setup(self):

        # ivc to keep the top level DVs
        self.add_subsystem("dvs", om.IndepVarComp(), promotes=["*"])

        self.add_subsystem(
            "scenario1",
            DAFoamBuilderUnsteady(solver_options=daOptions, mesh_options=None),
            promotes=["*"],
        )

    def configure(self):

        nParameters = self.scenario1.solver.DASolver.getNRegressionParameters("reg_model1")
        parameter0 = (np.random.rand(nParameters) - 0.5) * 0.05
        self.dvs.add_output("reg_model1", val=parameter0)

        # define the design variables to the top level
        self.add_design_var("reg_model1", lower=-100.0, upper=100.0, scaler=1.0)
        # add the objective
        self.add_objective("obj", scaler=1.0)


# OpenMDAO setup
prob = om.Problem()
prob.model = Top()
prob.setup(mode="rev")
om.n2(prob, show_browser=False, outfile="mphys.html")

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
        "Major iterations limit": 50,
        "Linesearch tolerance": 0.999,
        "Hessian updates": 50,
        "Nonderivative linesearch": None,
        "Print file": "opt_SNOPT_print.txt",
        "Summary file": "opt_SNOPT_summary.txt",
    }
elif args.optimizer == "Uno":
    prob.driver.opt_settings = {
        "preset": "filtersqp",
        "globalization_mechanism": "LS",
        "LS_backtracking_ratio": 0.5,
        "globalization_strategy": "fletcher_filter_method",
        "hessian_model": "LBFGS",
        "max_iterations": 100,
        "primal_tolerance": 1e-4,
        "loose_primal_tolerance": 1e-3,
        "dual_tolerance": 1e-4,
        "loose_dual_tolerance": 1e-3,
        "quasi_newton_memory_size": 50,
        "logger": "INFO",
        "logger_stream": "opt_Uno.txt",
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
prob.driver.hist_file = "OptView.hst"

if args.task == "run_driver":
    # run the optimization
    prob.run_driver()
    opt_dv = {
        "reg_model1": prob.get_val("reg_model1").tolist(),
    }
    with open("designVariable.json", "w") as f:
        json.dump(opt_dv, f)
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
