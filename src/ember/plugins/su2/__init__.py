"""SU2 support for EMBER CFD.

Plugs into the PEP 420 namespace ``ember.plugins.su2``. Core ``ember`` carries
no SU2 knowledge; install this plugin (``ember-cfd-su2``) to use it.
"""

from ember.plugins.su2._mesh import write_su2_mesh
from ember.plugins.su2._convergence import parse_su2_history
from ember.plugins.su2._inlet import write_inlet_profile
from ember.plugins.su2._results import read_solution
from ember.plugins.su2._solver import SU2Solver

__all__ = [
    "write_su2_mesh",
    "write_inlet_profile",
    "parse_su2_history",
    "read_solution",
    "SU2Solver",
]
