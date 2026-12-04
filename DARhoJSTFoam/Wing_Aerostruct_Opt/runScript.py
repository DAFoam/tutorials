#!/usr/bin/env python
import os
import argparse
import numpy as np
from mpi4py import MPI
import openmdao.api as om
from mphys.core import Multipoint
from mphys import MPhysVariables
from dafoam.mphys import DAFoamBuilder, OptFuncs
from tacs.mphys import TacsBuilder
from funtofem.mphys import MeldBuilder
from mphys.scenarios import ScenarioAeroStructural
from pygeo.mphys import OM_DVGEOCOMP
from pygeo import geo_utils

import tacsSetup

parser = argparse.ArgumentParser()
# Uno is the default for the 20-step tutorial run.
parser.add_argument(
    "-optimizer",
    help="optimizer to use",
    choices=["Uno", "SNOPT", "IPOPT", "SLSQP"],
    default="Uno",
)
# which task to run. Options are: run_driver (default), run_model, compute_totals, check_totals
parser.add_argument("-task", help="type of run to do", type=str, default="run_driver")
args = parser.parse_args()

# =============================================================================
# Input Parameters
# =============================================================================

mach = 0.75
p0 = 101325.0
nuTilda0 = 4.5e-5
T0 = 300.0
nuTilda0 = 4.5e-5
# Use the same freestream Mach for the boundary velocity and JST scaling.
U0 = float(mach * np.sqrt(1.4 * 287.0 * T0))
CL_target = 0.5
aoa0 = 2.0
rho0 = p0 / T0 / 287.0
A0 = 45.5
# The lift axis is y, so the incidence rotates the velocity in the x-y plane.
Ux = float(U0 * np.cos(np.deg2rad(aoa0)))
Uy = float(U0 * np.sin(np.deg2rad(aoa0)))

daOptions = {
    "designSurfaces": ["wing"],
    "solverName": "DARhoJSTFoam",
    "rhoJST": {
        "shockSensor": "entropy",
        # the mesh does not converg with the default k4, we had to use 0.04 to stablize the flow.A0
        "jst_coeffs": {"jst_k2": 0.25, "jst_k4": 0.04},
        "ANK": {
            "maxIters": 300,
            "relTol": 1e-7,
            "turbDecoupledIters": 10,
            "turbDecoupledTol": 1e-2,
            "secondOrdSwitchTol": 1e-3,
            "GMRESMaxIters": 100,
            "ASMOverlap": 2,
            "GlobalPCIters": 2,
            "LocalPCIters": 3,
            "PCFillLevel": 3,
        },
        "NK": {
            "active": False,
            "relTol": 1e-8,
            "GMRESMaxIters": 100,
            "ASMOverlap": 2,
            "GlobalPCIters": 2,
            "LocalPCIters": 1,
            "PCFillLevel": 3,
        },
    },
    "primalInitCondition": {
        "U": [Ux, Uy, 0.0],
        "p": p0,
        "T": T0,
        "nuTilda": nuTilda0,
    },
    "primalBC": {
        "U0": {"variable": "U", "patches": ["inout"], "value": [Ux, Uy, 0.0]},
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
    "adjStateOrdering": "cell",
    "adjEqnOption": {
        "gmresRelTol": 1.0e-2,  # set relative tolerance for block Gauss-Seidel adjoint
        "jacMatReOrdering": "natural",
        "useNonZeroInitGuess": True,
        "dynAdjustTol": True,
    },
    "normalizeStates": {
        "U": U0,
        "p": p0,
        "T": T0,
        "nuTilda": nuTilda0 * 10.0,
    },
    "checkMeshThreshold": {
        "maxAspectRatio": 10000.0,
        "maxNonOrth": 70.0,
        "maxSkewness": 4.0,
    },
    "inputInfo": {
        "aero_vol_coords": {"type": "volCoord", "components": ["solver", "function"]},
        "patchV": {
            "type": "patchVelocity",
            "patches": ["inout"],
            "flowAxis": "x",
            "normalAxis": "y",
            "components": ["solver", "function"],
        },
    },
    "outputInfo": {
        "f_aero": {
            "type": "forceCouplingOutput",
            "patches": ["wing"],
            "components": ["forceCoupling"],
            "pRef": p0,
        },
    },
}

# Mesh deformation setup
meshOptions = {
    "gridFile": os.getcwd(),
    "fileType": "OpenFOAM",
    # point and normal for the symmetry plane
    "symmetryPlanes": [[[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]]],
}

# TACS Setup
tacsOptions = {
    "element_callback": tacsSetup.element_callback,
    "problem_setup": tacsSetup.problem_setup,
    "mesh_file": "./wingbox.bdf",
    # Feed the MELD-transferred aerodynamic loads into the structural solve.
    "coupling_loads": [MPhysVariables.Structures.Loads.AERODYNAMIC],
}


class Top(Multipoint):
    def setup(self):

        # create the builder to initialize the DASolvers
        aero_builder = DAFoamBuilder(daOptions, meshOptions, scenario="aerostructural")
        aero_builder.initialize(self.comm)

        # add the aerodynamic mesh component
        self.add_subsystem("mesh_aero", aero_builder.get_mesh_coordinate_subsystem())

        # create the builder to initialize TACS
        struct_builder = TacsBuilder(**tacsOptions)
        struct_builder.initialize(self.comm)

        # add the structure mesh component
        self.add_subsystem(
            "mesh_struct", struct_builder.get_mesh_coordinate_subsystem()
        )

        # load and displacement transfer builder (meld), isym sets the symmetry plan axis (k)
        xfer_builder = MeldBuilder(
            aero_builder, struct_builder, isym=2, check_partials=True
        )
        xfer_builder.initialize(self.comm)

        # add the design variable component to keep the top level design variables
        dvs = self.add_subsystem("dvs", om.IndepVarComp(), promotes=["*"])

        # add the geometry component (FFD)
        self.add_subsystem("geometry", OM_DVGEOCOMP(file="FFD/FFD.xyz", type="ffd"))

        # primal and adjoint solution options, i.e., nonlinear block Gauss-Seidel for aerostructural analysis
        # and linear block Gauss-Seidel for the coupled adjoint
        nonlinear_solver = om.NonlinearBlockGS(
            maxiter=25, iprint=2, use_aitken=True, rtol=1e-8, atol=1.0
        )
        linear_solver = om.LinearBlockGS(
            maxiter=25, iprint=2, use_aitken=True, rtol=1e-6, atol=1e-6
        )
        # add the coupling aerostructural scenario
        self.mphys_add_scenario(
            "scenario1",
            ScenarioAeroStructural(
                aero_builder=aero_builder,
                struct_builder=struct_builder,
                ldxfer_builder=xfer_builder,
            ),
            nonlinear_solver,
            linear_solver,
        )

        # need to manually connect the vars in the geo component to scenario1
        for discipline in ["aero", "struct"]:
            self.connect(
                "geometry.x_%s0_geometry_output" % discipline,
                "scenario1.x_%s0" % discipline,
            )

        # Hold the structural shell thickness at the MACH tutorial value.
        ndv_struct = struct_builder.get_ndv()
        dvs.add_output("dv_struct", np.full(ndv_struct, 0.01))
        self.connect("dv_struct", "scenario1.dv_struct")

        # more manual connection
        self.connect("mesh_aero.x_aero0", "geometry.x_aero0_geometry_input")
        self.connect("mesh_struct.x_struct0_mesh", "geometry.x_struct0_geometry_input")

    def configure(self):

        # call this to configure the coupling solver
        super().configure()

        # get the surface coordinates from the mesh component
        points = self.mesh_aero.mphys_get_surface_mesh()

        # add pointset for both aero and struct
        self.geometry.nom_add_discipline_coords(
            MPhysVariables.Aerodynamics.Surface.Geometry, points
        )
        self.geometry.nom_add_discipline_coords(MPhysVariables.Structures.Geometry)

        # set the triangular points to the geometry component for geometric constraints
        tri_points = self.mesh_aero.mphys_get_triangulated_surface()
        self.geometry.nom_setConstraintSurface(tri_points)

        # Create reference axis for the twist variable
        nRefAxPts = self.geometry.nom_addRefAxis(
            name="wingAxis", xFraction=0.25, alignIndex="k"
        )

        # Set up global design variables. We dont change the root twist
        def twist(val, geo):
            for i in range(1, nRefAxPts):
                geo.rot_z["wingAxis"].coef[i] = -val[i - 1]

        # add twist variable
        self.geometry.nom_addGlobalDV(
            dvName="twist", value=np.zeros(nRefAxPts - 1), func=twist
        )

        # add shape variable
        pts = self.geometry.nom_getDVGeo().getLocalIndex(0)
        indexList = pts.flatten()
        PS = geo_utils.PointSelect("list", indexList)
        nShapes = self.geometry.nom_addLocalDV(dvName="shape", pointSelect=PS)

        # setup the volume and thickness constraints
        leList = [[0.1, 0, 0.01], [7.5, 0, 13.9]]
        teList = [[4.9, 0, 0.01], [8.9, 0, 13.9]]
        self.geometry.nom_addThicknessConstraints2D(
            "thickcon", leList, teList, nSpan=10, nChord=10
        )
        self.geometry.nom_addVolumeConstraint(
            "volcon", leList, teList, nSpan=10, nChord=10
        )
        # add the LE/TE constraints
        self.geometry.nom_add_LETEConstraint("lecon", volID=0, faceID="iLow")
        self.geometry.nom_add_LETEConstraint("tecon", volID=0, faceID="iHigh")

        # add the design variables to the dvs component's output
        self.dvs.add_output("twist", val=np.zeros(nRefAxPts - 1))
        self.dvs.add_output("shape", val=np.zeros(nShapes))
        self.dvs.add_output("patchV", val=np.array([U0, aoa0]))
        # manually connect the dvs output to the geometry and scenario1
        self.connect("twist", "geometry.twist")
        self.connect("shape", "geometry.shape")
        self.connect("patchV", "scenario1.patchV")

        # define the design variables
        self.add_design_var("twist", lower=-10.0, upper=10.0, scaler=0.1)
        self.add_design_var("shape", lower=-1.0, upper=1.0, scaler=10.0)
        self.add_design_var("patchV", indices=[1], lower=0.0, upper=10.0, scaler=0.1)

        # add constraints and the objective
        self.add_objective("scenario1.aero_post.CD")
        self.add_constraint("scenario1.aero_post.CL", equals=CL_target)
        # stress constraint
        self.add_constraint("scenario1.ks_vmfailure", lower=0.0, upper=1.0)
        self.add_constraint("geometry.thickcon", lower=0.5, upper=3.0)
        self.add_constraint("geometry.volcon", lower=1.0)
        self.add_constraint("geometry.tecon", equals=0.0, linear=True)
        self.add_constraint("geometry.lecon", equals=0.0, linear=True)


# OpenMDAO setup
prob = om.Problem(model=Top())
# use pyoptsparse to setup optimization
prob.driver = om.pyOptSparseDriver()
prob.driver.options["optimizer"] = args.optimizer
# options for optimizers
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
        "ACC": 1.0e-6,
        "MAXIT": 100,
        "IFILE": "opt_SLSQP.txt",
    }

prob.driver.options["hist_file"] = "OptView.hst"


prob.setup(mode="rev")

if args.task == "run_driver":
    # Trim incidence to the target lift before optimization.
    optFuncs = OptFuncs(daOptions, prob)
    optFuncs.findFeasibleDesign(
        ["scenario1.aero_post.CL"], ["patchV"], targets=[CL_target], designVarsComp=[1]
    )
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
