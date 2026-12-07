"""
CalculiX thermo-mechanical deck writer, solver wrapper and result parser.

The deck is written directly from node/element arrays rather than through
Gmsh's built-in .inp exporter. That way we control the node and element sets
the deck refers to (the first version referenced sets that were never
defined) and the 10-node tetrahedron ordering is explicit:

  Gmsh tet10 mid-edge nodes : 4:(0-1) 5:(1-2) 6:(2-0) 7:(3-0) 8:(3-2) 9:(3-1)
  CalculiX C3D10            : 4:(0-1) 5:(1-2) 6:(2-0) 7:(0-3) 8:(1-3) 9:(2-3)

Only the last two mid-edge nodes change places (0-based indices 8 and 9).
Skipping this swap gives elements with a negative Jacobian and a failed solve.

Units: mm - tonne - s - N - MPa - degC.
"""
from __future__ import annotations

import os
import shutil
import subprocess

import numpy as np

from . import config as cfg


# --------------------------------------------------------------------------
# Deck writing (pure Python, no Gmsh needed)
# --------------------------------------------------------------------------
def gmsh_tet10_to_calculix(elem_nodes):
    """Reorder (n_elem, 10) Gmsh tet10 connectivity to CalculiX C3D10 order."""
    out = np.array(elem_nodes, copy=True)
    out[:, [8, 9]] = out[:, [9, 8]]
    return out


def _write_id_list(f, ids, per_line=16):
    ids = [int(i) for i in ids]
    for start in range(0, len(ids), per_line):
        f.write(", ".join(str(i) for i in ids[start:start + per_line]) + "\n")


def write_calculix_deck(path, node_ids, coords, elem_ids, elem_nodes_gmsh,
                        rpm=cfg.RPM, tip_temp=cfg.TIP_TEMP, root_temp=cfg.ROOT_TEMP,
                        z_tol=1e-3):
    """
    Write a steady-state thermal + static structural deck.
      * root face (min Z) : fully fixed, held at `root_temp`
      * tip face  (max Z) : held at `tip_temp`
      * centrifugal load about the rotor axis defined in config
    """
    node_ids = np.asarray(node_ids, dtype=int)
    coords = np.asarray(coords, dtype=float).reshape(-1, 3)
    elem_ids = np.asarray(elem_ids, dtype=int)
    elem_nodes = gmsh_tet10_to_calculix(np.asarray(elem_nodes_gmsh, dtype=int))

    z = coords[:, 2]
    root_nodes = node_ids[np.isclose(z, z.min(), atol=z_tol)]
    tip_nodes = node_ids[np.isclose(z, z.max(), atol=z_tol)]
    omega_sq = (rpm * 2.0 * np.pi / 60.0) ** 2

    with open(path, "w") as f:
        f.write("*HEADING\nBlade root thermo-mechanical analysis (Inconel 718)\n")
        f.write("*NODE\n")
        for nid, (x, y, zz) in zip(node_ids, coords):
            f.write(f"{nid}, {x:.6f}, {y:.6f}, {zz:.6f}\n")
        f.write("*ELEMENT, TYPE=C3D10, ELSET=EALL\n")
        for eid, conn in zip(elem_ids, elem_nodes):
            f.write(f"{eid}, " + ", ".join(str(int(n)) for n in conn) + "\n")

        f.write("*NSET, NSET=NALL\n")
        _write_id_list(f, node_ids)
        f.write("*NSET, NSET=ROOT_FIXED\n")
        _write_id_list(f, root_nodes)
        f.write("*NSET, NSET=TIP_HOT\n")
        _write_id_list(f, tip_nodes)

        f.write(f"""** Inconel 718, room-temperature properties (no temperature dependence)
*MATERIAL, NAME=INCONEL718
*ELASTIC
{cfg.E_MODULUS}, {cfg.POISSON}
*DENSITY
{cfg.DENSITY}
*EXPANSION, ZERO={cfg.AMBIENT_TEMP}
{cfg.CTE}
*CONDUCTIVITY
{cfg.CONDUCTIVITY}
*SPECIFIC HEAT
{cfg.SPECIFIC_HEAT}
*SOLID SECTION, ELSET=EALL, MATERIAL=INCONEL718
*INITIAL CONDITIONS, TYPE=TEMPERATURE
NALL, {cfg.AMBIENT_TEMP}
** Steady-state conduction first, then the structural solve at that temperature field
*STEP
*UNCOUPLED TEMPERATURE-DISPLACEMENT, STEADY STATE
1.0, 1.0
*BOUNDARY
ROOT_FIXED, 1, 3, 0.0
ROOT_FIXED, 11, 11, {root_temp}
TIP_HOT, 11, 11, {tip_temp}
*DLOAD
EALL, CENTRIF, {omega_sq:.2f}, {cfg.ROTOR_AXIS_POINT[0]}, {cfg.ROTOR_AXIS_POINT[1]}, {cfg.ROTOR_AXIS_POINT[2]}, {cfg.ROTOR_AXIS_DIR[0]}, {cfg.ROTOR_AXIS_DIR[1]}, {cfg.ROTOR_AXIS_DIR[2]}
*NODE PRINT, NSET=NALL
U, NT
*EL PRINT, ELSET=EALL
S
*END STEP
""")
    return {"nodes": len(node_ids), "elements": len(elem_ids),
            "root_nodes": len(root_nodes), "tip_nodes": len(tip_nodes)}


def export_msh_to_calculix(msh_path, inp_path, **kwargs):
    """Read a Gmsh .msh (quadratic tets) and write the CalculiX deck."""
    import gmsh

    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.open(msh_path)
        node_tags, node_coords, _ = gmsh.model.mesh.getNodes()
        types, tags, conn = gmsh.model.mesh.getElements(dim=3)
    finally:
        gmsh.finalize()
    if 11 not in list(types):
        raise RuntimeError("No 10-node tetrahedra found: was the mesh generated with ElementOrder 2?")
    i = list(types).index(11)                   # Gmsh element type 11 = 10-node tetrahedron
    stats = write_calculix_deck(inp_path, node_tags, node_coords, tags[i],
                                np.asarray(conn[i]).reshape(-1, 10), **kwargs)
    print(f"  wrote CalculiX deck {inp_path}: {stats}")
    return stats


# --------------------------------------------------------------------------
# Running the solver and reading results
# --------------------------------------------------------------------------
def von_mises(sxx, syy, szz, sxy, sxz, syz):
    return np.sqrt(0.5 * ((sxx - syy) ** 2 + (syy - szz) ** 2 + (szz - sxx) ** 2
                          + 6.0 * (sxy ** 2 + sxz ** 2 + syz ** 2)))


def parse_dat_stresses(dat_path):
    """
    Read element stresses from a CalculiX .dat file.
    Stress rows have 8 columns: element, integration point, sxx syy szz sxy sxz syz.
    (Nodal rows from *NODE PRINT only have 5 columns, so they are skipped.)
    Returns (element_ids, integration_points, von_mises) as arrays.
    """
    elems, ips, vms = [], [], []
    with open(dat_path) as f:
        for line in f:
            parts = line.split()
            if len(parts) != 8 or not (parts[0].isdigit() and parts[1].isdigit()):
                continue
            try:
                s = [float(x) for x in parts[2:8]]
            except ValueError:
                continue
            elems.append(int(parts[0]))
            ips.append(int(parts[1]))
            vms.append(float(von_mises(*s)))
    return np.array(elems), np.array(ips), np.array(vms)


def run_calculix_and_parse(inp_path, output_csv):
    """Run `ccx` on the deck and save per-integration-point Von Mises stress to CSV."""
    import pandas as pd

    ccx = shutil.which("ccx")
    if ccx is None:
        print("  CalculiX (ccx) not found on PATH. Install it (e.g. `sudo apt install calculix-ccx`) "
              "and re-run with --fea.")
        return None
    folder, fname = os.path.split(os.path.abspath(inp_path))
    job = os.path.splitext(fname)[0]
    proc = subprocess.run([ccx, job], cwd=folder, capture_output=True, text=True)
    if proc.returncode != 0:
        tail = "\n".join((proc.stdout + proc.stderr).strip().splitlines()[-15:])
        raise RuntimeError(f"CalculiX failed (exit {proc.returncode}). Last output:\n{tail}")

    dat = os.path.join(folder, f"{job}.dat")
    if not os.path.exists(dat):
        raise RuntimeError(f"CalculiX finished but {dat} was not written")
    elems, ips, vm = parse_dat_stresses(dat)
    os.makedirs(os.path.dirname(os.path.abspath(output_csv)), exist_ok=True)
    pd.DataFrame({"element_id": elems, "integration_point": ips,
                  "von_mises_mpa": vm}).to_csv(output_csv, index=False)
    peak = float(vm.max()) if vm.size else 0.0
    print(f"  extracted {vm.size} stress points, peak Von Mises {peak:.2f} MPa -> {output_csv}")
    return peak
