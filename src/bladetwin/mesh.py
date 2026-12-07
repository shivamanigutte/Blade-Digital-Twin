"""
Gmsh volume meshing with local refinement around the crack.

Produces quadratic tetrahedra (10-node, the C3D10 equivalent). Element size is
set only by the refinement field, so we switch off Gmsh's other size sources
(boundary extension, point sizes, curvature) that would otherwise override it.
"""
from __future__ import annotations

from . import config as cfg


def generate_3d_fea_mesh(step_path, msh_path, crack_center=cfg.CRACK_CENTRE,
                         fine=cfg.MESH_FINE, coarse=cfg.MESH_COARSE,
                         radius=cfg.MESH_REFINE_RADIUS, transition=cfg.MESH_TRANSITION):
    import gmsh

    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("BladeRoot3D")
        gmsh.model.occ.importShapes(step_path)
        gmsh.model.occ.synchronize()

        field = gmsh.model.mesh.field.add("Ball")
        setn = gmsh.model.mesh.field.setNumber
        setn(field, "VIn", fine)
        setn(field, "VOut", coarse)
        setn(field, "Radius", radius)
        setn(field, "Thickness", transition)     # smooth grading between fine and coarse
        setn(field, "XCenter", crack_center[0])
        setn(field, "YCenter", crack_center[1])
        setn(field, "ZCenter", crack_center[2])
        gmsh.model.mesh.field.setAsBackgroundMesh(field)

        gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
        gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
        gmsh.option.setNumber("Mesh.ElementOrder", 2)

        volumes = [tag for dim, tag in gmsh.model.getEntities(3)]
        gmsh.model.addPhysicalGroup(3, volumes, name="BLADE")
        gmsh.model.mesh.generate(3)
        gmsh.write(msh_path)

        nodes = len(gmsh.model.mesh.getNodes()[0])
        print(f"  quadratic tetrahedral mesh saved to {msh_path} ({nodes} nodes)")
        return nodes
    finally:
        gmsh.finalize()
