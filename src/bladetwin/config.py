"""
Every number that the rest of the project depends on lives here.

If you want to try a different blade, load case or material, this is the
only file you should need to touch. Units are stated next to each value,
because mixing mm / m and MPa / Pa is the classic way to get a wrong answer
that still looks plausible.

Unit system for the FEA deck is the usual CalculiX one: mm - tonne - s - N - MPa.
"""

# --------------------------------------------------------------------------
# Geometry (mm)
# --------------------------------------------------------------------------
BLADE_HEIGHT = 80.0          # along Z, root at the bottom
BLADE_WIDTH = 40.0           # along X
BLADE_THICKNESS = 15.0       # along Y (the crack starts on the Y = -thickness/2 face)
DEFAULT_FILLET_R = 3.5       # root fillet radius
CRACK_CENTRE_Z = -BLADE_HEIGHT / 6.0   # where along the blade the crack sits
CRACK_GAP = 0.15             # thickness of the thin slot that represents the crack

# Dovetail-style grooves cut into both side faces (simplified contact grooves)
GROOVE_CENTRE_Z = -BLADE_HEIGHT / 3.0
GROOVE_DEPTH = 5.0
GROOVE_HALF_OPEN = 3.0       # half-width at the face
GROOVE_HALF_DEEP = 5.0       # half-width at the bottom of the groove (undercut)

# Crack centre on the surface (x, y, z). Used by the mesh refinement field.
CRACK_CENTRE = (0.0, -BLADE_THICKNESS / 2.0, CRACK_CENTRE_Z)

# --------------------------------------------------------------------------
# Crack growth law (Paris law, coupled for depth `a` and surface half-length `c`)
#   da/dN = C * exp(BETA_T * (dT - T_REF)) * (dK_a)^M       [mm / cycle]
#   dK in MPa*sqrt(m), a and c in mm
# C_PARIS was calibrated so that the nominal operating point below fails
# after roughly 40,000 cycles. It is a demo value, NOT a measured Inconel 718
# constant: swap in your own test data before drawing real conclusions.
# --------------------------------------------------------------------------
PARIS_M = 3.0
C_PARIS = 1.08e-9          # (mm/cycle) / (MPa*sqrt(m))^M   (set by scripts/calibrate_paris.py)
BETA_T = 0.0015              # 1/degC, temperature sensitivity of C
T_REF = 400.0                # degC, reference temperature delta

A0 = 1.0                     # initial crack depth (mm)
C0 = 2.0                     # initial surface half-length (mm)
A_CRIT = 6.5                 # failure threshold on crack depth (mm)

# --------------------------------------------------------------------------
# Operating envelope used to build the synthetic training set
# --------------------------------------------------------------------------
N_MAX = 60_000.0                         # cycles, upper end of the PINN's input range
STRESS_RANGE = (190.0, 290.0)            # MPa nominal stress range
FILLET_RANGE = (2.5, 4.5)                # mm
TEMP_RANGE = (350.0, 600.0)              # degC temperature delta

# The "nominal" operating point we run the digital-twin demo at
OP_STRESS = 245.0
OP_FILLET = 3.5
OP_TEMP = 500.0

# --------------------------------------------------------------------------
# FEA (CalculiX) settings
# --------------------------------------------------------------------------
RPM = 15_000.0
TIP_TEMP = 850.0             # degC
ROOT_TEMP = 400.0            # degC
AMBIENT_TEMP = 20.0          # degC
# Inconel 718 at room temperature, mm-tonne-s units
E_MODULUS = 200_000.0        # MPa
POISSON = 0.29
DENSITY = 8.19e-9            # tonne/mm^3
CTE = 1.3e-5                 # 1/K
CONDUCTIVITY = 11.4          # mW/(mm*K)  (= W/(m*K))
SPECIFIC_HEAT = 435.0e6      # mJ/(tonne*K)  (= 435 J/(kg*K))
ROTOR_AXIS_POINT = (0.0, 0.0, -50.0)     # a point on the rotation axis (mm)
ROTOR_AXIS_DIR = (1.0, 0.0, 0.0)

# --------------------------------------------------------------------------
# Mesh sizes (mm)
# --------------------------------------------------------------------------
MESH_FINE = 0.5              # near the crack front (go down to 0.25 if you have the RAM)
MESH_COARSE = 3.0            # far field
MESH_REFINE_RADIUS = 5.0
MESH_TRANSITION = 8.0

# --------------------------------------------------------------------------
# Sensor model / filter noise (synthetic sensors)
# --------------------------------------------------------------------------
SENSOR_STD = (0.03, 0.03)    # std dev of [strain ratio, frequency shift] readings

# --------------------------------------------------------------------------
# Digital-twin alert thresholds (remaining cycles)
# --------------------------------------------------------------------------
RUL_WARNING = 10_000.0
RUL_CRITICAL = 3_000.0
