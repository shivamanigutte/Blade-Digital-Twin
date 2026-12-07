"""
Parametric 3D blade-root geometry (CadQuery).

A rectangular block with a dovetail-style groove on each side face, rounded
root edges, and a thin semi-elliptical surface crack on the front face.

Crack orientation: the blade is loaded along Z (centrifugal pull), so the
crack plane is normal to Z. It is a thin elliptical disc in the XY plane
centred on the front surface; the half that lies inside the block is the
semi-elliptical crack, with half-length `c` along X and depth `a` along Y.
"""
from __future__ import annotations

from . import config as cfg


def _safe_fillet(solid, radius):
    """
    Fillet every edge parallel to Y. OpenCascade refuses fillets that are too
    big for the local geometry, so retry with a smaller radius instead of
    crashing. Returns (solid, radius_actually_used).
    """
    r = radius
    while r >= 0.5:
        try:
            return solid.edges("|Y").fillet(r), r
        except Exception:                       # OCC raises a plain StdFail error
            r *= 0.85
    print("  warning: fillet failed for all radii down to 0.5 mm; continuing without fillets")
    return solid, 0.0


def build_3d_blade_root(height=cfg.BLADE_HEIGHT, width=cfg.BLADE_WIDTH,
                        thickness=cfg.BLADE_THICKNESS, fillet_r=cfg.DEFAULT_FILLET_R,
                        crack_depth_a=2.0, crack_half_len_c=4.0):
    import cadquery as cq

    body = cq.Workplane("XY").box(width, thickness, height)

    # 1. dovetail-style grooves (trapezoids that widen inside the block).
    #    Drawn in the XZ plane: local x = global X, local y = global Z.
    zc, depth = cfg.GROOVE_CENTRE_Z, cfg.GROOVE_DEPTH
    open_hw, deep_hw = cfg.GROOVE_HALF_OPEN, cfg.GROOVE_HALF_DEEP
    slope = (deep_hw - open_hw) / depth
    out_hw = open_hw - slope * 1.0              # extend 1 mm outside the face for a clean cut

    def groove(side):                            # side = -1 (left) or +1 (right)
        x_face = side * width / 2.0
        x_out = x_face + side * 1.0
        x_deep = x_face - side * depth
        pts = [(x_out, zc - out_hw), (x_deep, zc - deep_hw),
               (x_deep, zc + deep_hw), (x_out, zc + out_hw)]
        return cq.Workplane("XZ").polyline(pts).close().extrude(thickness, both=True)

    blade = body.cut(groove(-1)).cut(groove(+1))

    # 2. rounded root edges
    blade, used_r = _safe_fillet(blade, fillet_r)
    if abs(used_r - fillet_r) > 1e-9:
        print(f"  note: requested fillet {fillet_r} mm, used {used_r:.2f} mm")

    # 3. semi-elliptical surface crack on the Y = -thickness/2 face
    crack = (cq.Workplane("XY")
             .workplane(offset=cfg.CRACK_CENTRE_Z - cfg.CRACK_GAP / 2.0)
             .center(0.0, -thickness / 2.0)
             .ellipse(crack_half_len_c, crack_depth_a)
             .extrude(cfg.CRACK_GAP))
    return blade.cut(crack)


def export_step(solid, path):
    import cadquery as cq
    cq.exporters.export(solid, path)
