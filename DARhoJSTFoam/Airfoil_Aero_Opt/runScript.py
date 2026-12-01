#!/usr/bin/env python
"""
DAFoam run script for the NACA0012 airfoil at a specified freestream Mach number
"""

# =============================================================================
# Imports
# =============================================================================
import os
import argparse
import numpy as np
from mpi4py import MPI
import openmdao.api as om
from mphys.core import Multipoint
from mphys import MPhysVariables
from dafoam.mphys import DAFoamBuilder, OptFuncs
from mphys.scenarios import ScenarioAerodynamic
from pygeo.mphys import OM_DVGEOCOMP

parser = argparse.ArgumentParser()
# Uno is the default for the 20-step tutorial run.
parser.add_argument("-optimizer", help="optimizer to use", choices=["Uno", "SNOPT", "IPOPT", "SLSQP"], default="Uno")
# which task to run. Options are: run_driver (default), run_model, compute_totals, check_totals
parser.add_argument("-task", help="type of run to do", type=str, default="run_driver")
args = parser.parse_args()

# =============================================================================
# Input Parameters
# =============================================================================
# Freestream Mach number. Enable low-Mach JST scaling below 0.3.
mach = 0.1
p0 = 101325.0
T0 = 300.0
# Use the same freestream Mach for the boundary velocity and JST scaling.
U0 = float(mach * np.sqrt(1.4 * 287.0 * T0))
nuTilda0 = 4.5e-5
CL_target = 0.5
aoa0 = 3.5
# Read the generated lattice width so force scaling and constraints follow the mesh span.
span = float(np.ptp(np.loadtxt("FFD.xyz", skiprows=2).reshape(3, -1)[1]))
A0 = 1.0 * span
# rho is used for normalizing CD and CL
rho0 = p0 / T0 / 287
Ux = float(U0 * np.cos(np.deg2rad(aoa0)))
Uz = float(U0 * np.sin(np.deg2rad(aoa0)))

# Input parameters for DAFoam
daOptions = {
    "designSurfaces": ["wing"],
    "solverName": "DARhoJSTFoam",
    "rhoJST": {
        "lowMach": mach < 0.3,
        "MachRef": mach,
        "shockSensor": "entropy",
        "jst_coeffs": {"jst_k2": 0.25, "jst_k4": 0.0165},
        "ANK": {
            "maxIters": 300,
            "relTol": 1e-4,
            "turbDecoupledIters": 100,
            "turbDecoupledTol": 1e-3,
            "GMRESMaxIters": 100,
            "ASMOverlap": 2,
            "GlobalPCIters": 2,
            "LocalPCIters": 3,
            "PCFillLevel": 2,
        },
        "NK": {
            "active": True,
            "relTol": 1e-8,
            "GMRESMaxIters": 100,
            "ASMOverlap": 2,
            "GlobalPCIters": 2,
            "LocalPCIters": 3,
            "PCFillLevel": 2,
        },
    },
    "primalInitCondition": {
        "U": [Ux, 0.0, Uz],
        "p": p0,
        "T": T0,
        "nuTilda": nuTilda0,
    },
    "primalBC": {
        "U0": {"variable": "U", "patches": ["inout"], "value": [Ux, 0.0, Uz]},
        "p0": {"variable": "p", "patches": ["inout"], "value": [p0]},
        "T0": {"variable": "T", "patches": ["inout"], "value": [T0]},
        "nuTilda0": {"variable": "nuTilda", "patches": ["inout"], "value": [nuTilda0]},
        "useWallFunction": True,
    },
    "function": {
        "CD": {
            "type": "force",
            "source": "patchToFace",
            "patches": ["wing"],
            "directionMode": "parallelToFlow",
            "patchVelocityInputName": "patchV",
            "scale": 1.0 / (0.5 * U0 * U0 * A0 * rho0),
        },
        "CL": {
            "type": "force",
            "source": "patchToFace",
            "patches": ["wing"],
            "directionMode": "normalToFlow",
            "patchVelocityInputName": "patchV",
            "scale": 1.0 / (0.5 * U0 * U0 * A0 * rho0),
        },
    },
    # Group the flow and turbulence states by cell for the adjoint ILU.
    "adjStateOrdering": "cell",
    "adjEqnOption": {
        "gmresRelTol": 1.0e-6,
        "pcFillLevel": 2,
        "jacMatReOrdering": "natural",
        "globalPCIters": 2,
        "asmOverlap": 2,
        "localPCIters": 3,
    },
    "normalizeStates": {
        "U": U0,
        "p": p0,
        "T": T0,
        "nuTilda": nuTilda0 * 10.0,
    },
    "checkMeshThreshold": {"maxAspectRatio": 10000.0, "maxNonOrth": 70.0, "maxSkewness": 4.0},
    "inputInfo": {
        "aero_vol_coords": {"type": "volCoord", "components": ["solver", "function"]},
        "patchV": {
            "type": "patchVelocity",
            "patches": ["inout"],
            "flowAxis": "x",
            "normalAxis": "z",
            "components": ["solver", "function"],
        },
    },
}

# Mesh deformation setup
meshOptions = {
    "gridFile": os.getcwd(),
    "fileType": "OpenFOAM",
    # point and normal for the symmetry plane
    "symmetryPlanes": [[[0.0, 0.0, 0.0], [0.0, 1.0, 0.0]], [[0.0, span, 0.0], [0.0, 1.0, 0.0]]],
}


# Top class to setup the optimization problem
class Top(Multipoint):
    def setup(self):

        # create the builder to initialize the DASolvers
        dafoam_builder = DAFoamBuilder(daOptions, meshOptions, scenario="aerodynamic")
        dafoam_builder.initialize(self.comm)

        # add the design variable component to keep the top level design variables
        self.add_subsystem("dvs", om.IndepVarComp(), promotes=["*"])

        # add the mesh component
        self.add_subsystem("mesh", dafoam_builder.get_mesh_coordinate_subsystem())

        # add the geometry component (FFD)
        self.add_subsystem("geometry", OM_DVGEOCOMP(file="FFD.xyz", type="ffd"))

        # add a scenario (flow condition) for optimization, we pass the builder
        # to the scenario to actually run the flow and adjoint
        self.mphys_add_scenario("scenario1", ScenarioAerodynamic(aero_builder=dafoam_builder))

        # need to manually connect the x_aero0 between the mesh and geometry components
        # here x_aero0 means the surface coordinates of structurally undeformed mesh
        self.connect("mesh.x_aero0", "geometry.x_aero0_geometry_input")
        # need to manually connect the x_aero0 between the geometry component and the scenario1
        # scenario group
        self.connect("geometry.x_aero0_geometry_output", "scenario1.x_aero")

    def configure(self):

        # get the surface coordinates from the mesh component
        points = self.mesh.mphys_get_surface_mesh()

        # add pointset to the geometry component
        self.geometry.nom_add_discipline_coords(MPhysVariables.Aerodynamics.Surface.Geometry, points)

        # set the triangular points to the geometry component for geometric constraints
        tri_points = self.mesh.mphys_get_triangulated_surface()
        self.geometry.nom_setConstraintSurface(tri_points)

        # use the shape function to define shape variables for 2D airfoil
        pts = self.geometry.nom_getDVGeo().getLocalIndex(0)
        dir_z = np.array([0.0, 0.0, 1.0])
        shapes = []
        for i in range(1, pts.shape[0] - 1):
            for j in range(pts.shape[1]):
                # k=0 and k=1 move together to ensure symmetry
                shapes.append({pts[i, j, 0]: dir_z, pts[i, j, 1]: dir_z})
        # LE/TE shape, the j=0 and j=1 move in opposite directions so that
        # the LE/TE are fixed
        for i in [0, pts.shape[0] - 1]:
            shapes.append({pts[i, 0, 0]: dir_z, pts[i, 0, 1]: dir_z, pts[i, 1, 0]: -dir_z, pts[i, 1, 1]: -dir_z})
        self.geometry.nom_addShapeFunctionDV(dvName="shape", shapes=shapes)

        # setup the volume and thickness constraints
        leList = [[1e-3, 0.9 * span, 0.0], [1e-3, 0.1 * span, 0.0]]
        teList = [[0.995 - 1e-3, 0.9 * span, 0.0], [0.995 - 1e-3, 0.1 * span, 0.0]]
        self.geometry.nom_addThicknessConstraints2D("thickcon", leList, teList, nSpan=2, nChord=10)
        self.geometry.nom_addVolumeConstraint("volcon", leList, teList, nSpan=2, nChord=10)
        self.geometry.nom_addLERadiusConstraints("rcon", leList, 2, [0.0, 0.0, 1.0], [-1.0, 0.0, 0.0])
        # NOTE: we no longer need to define the sym and LE/TE constraints
        # because these constraints are defined in the above shape function

        # add the design variables to the dvs component's output
        self.dvs.add_output("shape", val=np.array([0] * len(shapes)))
        self.dvs.add_output("patchV", val=np.array([U0, aoa0]))
        # manually connect the dvs output to the geometry and scenario1
        self.connect("patchV", "scenario1.patchV")
        self.connect("shape", "geometry.shape")

        # define the design variables to the top level
        self.add_design_var("shape", lower=-1.0, upper=1.0, scaler=30.0)
        # here we fix the U0 magnitude and allows the aoa to change
        self.add_design_var("patchV", indices=[1], lower=0.0, upper=10.0, scaler=0.1)

        # add objective and constraints to the top level
        self.add_objective("scenario1.aero_post.CD", scaler=1.0)
        self.add_constraint("scenario1.aero_post.CL", equals=CL_target, scaler=10.0)
        self.add_constraint("geometry.thickcon", lower=0.5, upper=3.0, scaler=1.0)
        self.add_constraint("geometry.volcon", lower=1.0, scaler=1.0)
        self.add_constraint("geometry.rcon", lower=0.8, scaler=1.0)


# OpenMDAO setup
prob = om.Problem()
prob.model = Top()
# use pyoptsparse to setup optimization
prob.driver = om.pyOptSparseDriver()
prob.driver.options["optimizer"] = args.optimizer
if args.optimizer == "SNOPT":
    prob.driver.opt_settings = {
        "Major feasibility tolerance": 1.0e-5,
        "Major optimality tolerance": 1.0e-5,
        "Minor feasibility tolerance": 1.0e-5,
        "Verify level": -1,
        "Function precision": 1.0e-5,
        "Major iterations limit": 100,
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
        "max_iterations": 20,
        "primal_tolerance": 1e-4,
        "loose_primal_tolerance": 1e-3,
        "dual_tolerance": 1e-4,
        "loose_dual_tolerance": 1e-3,
        "quasi_newton_memory_size": 50,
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

prob.driver.options["debug_print"] = ["nl_cons", "objs", "desvars"]
prob.driver.options["print_opt_prob"] = True
prob.driver.options["hist_file"] = f"OptView.hst"

prob.setup(mode="rev")
om.n2(prob, show_browser=False, outfile="mphys.html")

# initialize the optimization function
optFuncs = OptFuncs(daOptions, prob)

if args.task == "run_driver":
    # solve CL
    optFuncs.findFeasibleDesign(["scenario1.aero_post.CL"], ["patchV"], targets=[CL_target], designVarsComp=[1])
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
