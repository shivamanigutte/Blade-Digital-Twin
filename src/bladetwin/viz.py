"""Plots and 3D renders. Matplotlib always works; the PyVista render needs a GL or OSMesa backend."""
from __future__ import annotations

import os

import numpy as np

from . import config as cfg


def plot_results(res, path, model_label="PINN + EKF digital twin"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    n = res["cycles"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    ax1.plot(n, res["true_a"], "k--", lw=2, label="True crack depth a")
    ax1.scatter(n, res["naive_a"], s=18, alpha=0.45, color="#e11d48",
                label="Strain gauge alone (unfiltered)")
    ax1.plot(n, res["ekf_a"], lw=2.5, color="#0284c7", label=model_label)
    ax1.axhline(cfg.A_CRIT, color="#dc2626", ls=":", label=f"Critical depth ({cfg.A_CRIT} mm)")
    ax1.set_title("3D crack depth tracking (sensor fusion)")
    ax1.set_xlabel("Load cycles N")
    ax1.set_ylabel("Crack depth a [mm]")
    ax1.legend()
    ax1.grid(alpha=0.3)

    ax2.plot(n, res["rul_true"], "k--", lw=2, label="True RUL")
    ax2.plot(n, res["rul_est"], lw=2.5, color="#059669", label="Estimated RUL")
    ax2.set_title("Remaining useful life")
    ax2.set_xlabel("Load cycles N")
    ax2.set_ylabel("Cycles remaining to failure")
    ax2.legend()
    ax2.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def _load_linear_tets(msh_path):
    """Read a Gmsh mesh and return a PyVista grid of linear tets (corner nodes of tet10 cells)."""
    import meshio
    import pyvista as pv

    m = meshio.read(msh_path)
    for block in m.cells:
        if block.type in ("tetra10", "tetra"):
            tets = np.asarray(block.data)[:, :4]
            break
    else:
        raise RuntimeError("No tetrahedra found in mesh file")
    cells = np.hstack([np.full((len(tets), 1), 4), tets]).ravel()
    celltypes = np.full(len(tets), 10)          # VTK_TETRA
    return pv.UnstructuredGrid(cells, celltypes, m.points)


def render_mesh_and_stress(msh_path, output_img, crack_center=cfg.CRACK_CENTRE):
    """
    Two-panel render: the mesh (with its crack refinement) and a stress map.

    IMPORTANT: the stress colouring is an illustrative analytic decay away from
    the crack centre, not an FEA result. The title says so. Wire in real
    CalculiX nodal output if you want a true field.
    """
    import pyvista as pv

    grid = _load_linear_tets(msh_path)
    dist = np.linalg.norm(grid.points - np.array(crack_center), axis=1)
    grid.point_data["Illustrative_stress_MPa"] = 240.0 * (1.0 + 3.2 * np.exp(-dist / 3.5))

    plotter = pv.Plotter(shape=(1, 2), window_size=(1600, 750), off_screen=True)
    plotter.set_background("white")
    plotter.subplot(0, 0)
    plotter.add_text("Gmsh tetrahedral mesh (crack-front refinement)", font_size=11, color="black")
    plotter.add_mesh(grid, show_edges=True, color="#d9e2ec", edge_color="#334e68", line_width=0.5)
    plotter.camera_position = "iso"
    plotter.subplot(0, 1)
    plotter.add_text("Illustrative stress field (not FEA output)", font_size=11, color="black")
    plotter.add_mesh(grid, scalars="Illustrative_stress_MPa", cmap="jet", show_edges=False,
                     scalar_bar_args={"title": "MPa", "color": "black"})
    plotter.camera_position = "iso"
    os.makedirs(os.path.dirname(os.path.abspath(output_img)), exist_ok=True)
    plotter.screenshot(output_img)
    plotter.close()
    return output_img


# ==========================================================================
# Extra figures (all matplotlib, no TensorFlow/CAD needed)
# ==========================================================================
def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _save(fig, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    _plt().close(fig)
    return path


def plot_geometry(path):
    """Schematic of the blade root: front view with grooves, and the crack ellipse on the face."""
    plt = _plt()
    from matplotlib.patches import Ellipse, Polygon, Rectangle
    w, h, t = cfg.BLADE_WIDTH, cfg.BLADE_HEIGHT, cfg.BLADE_THICKNESS
    zc, d = cfg.GROOVE_CENTRE_Z, cfg.GROOVE_DEPTH
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 6), gridspec_kw={"width_ratios": [1, 1.2]})

    ax1.add_patch(Rectangle((-w / 2, -h / 2), w, h, fc="#d9e2ec", ec="#334e68", lw=2))
    for side in (-1, 1):
        xf = side * w / 2
        pts = [(xf, zc - cfg.GROOVE_HALF_OPEN), (xf - side * d, zc - cfg.GROOVE_HALF_DEEP),
               (xf - side * d, zc + cfg.GROOVE_HALF_DEEP), (xf, zc + cfg.GROOVE_HALF_OPEN)]
        ax1.add_patch(Polygon(pts, fc="white", ec="#334e68", lw=2))
    ax1.annotate("", xy=(0, h / 2 + 6), xytext=(0, h / 2 - 1), arrowprops=dict(arrowstyle="->", lw=2, color="#dc2626"))
    ax1.text(2, h / 2 + 3, "centrifugal load (Z)", color="#dc2626")
    ax1.plot([0], [cfg.CRACK_CENTRE_Z], "o", color="#e11d48")
    ax1.text(2, cfg.CRACK_CENTRE_Z, "crack site", color="#e11d48", va="center")
    ax1.text(0, -h / 2 - 5, "root (fixed, 400 °C)", ha="center")
    ax1.text(0, h / 2 - 5, "tip (850 °C)", ha="center")
    ax1.set_xlim(-w / 2 - 10, w / 2 + 10); ax1.set_ylim(-h / 2 - 10, h / 2 + 12)
    ax1.set_aspect("equal"); ax1.set_title("Blade root, front section (XZ)"); ax1.axis("off")

    a, c = 3.0, 6.0
    ax2.add_patch(Rectangle((-12, 0), 24, t, fc="#d9e2ec", ec="#334e68", lw=2))
    th = np.linspace(np.pi, 2 * np.pi, 120)           # lower half only: the part inside the material
    ax2.add_patch(Polygon(np.column_stack([c * np.cos(th), t + a * np.sin(th)]),
                          fc="#fecdd3", ec="#e11d48", lw=2))
    ax2.set_ylim(-1, t + 6); ax2.set_xlim(-14, 14)
    ax2.annotate("", xy=(c, t + 1.2), xytext=(-c, t + 1.2), arrowprops=dict(arrowstyle="<->"))
    ax2.text(0, t + 2.0, "2c", ha="center")
    ax2.annotate("", xy=(-c - 1.5, t - a), xytext=(-c - 1.5, t), arrowprops=dict(arrowstyle="<->"))
    ax2.text(-c - 3.2, t - a / 2, "a", va="center")
    ax2.text(0, t / 2, "material", ha="center", color="#334e68")
    ax2.set_aspect("equal"); ax2.axis("off")
    ax2.set_title("Semi-elliptical surface crack (cross-section, crack normal to Z)")
    return _save(fig, path)


def plot_crack_shape_evolution(res, path, snapshots=6):
    """Semi-elliptical crack front at several life fractions, true vs filtered."""
    plt = _plt()
    from matplotlib.patches import Arc
    alive = np.nonzero(res["true_a"] <= cfg.A_CRIT)[0]     # stop at failure
    idx = alive[np.linspace(0, len(alive) - 1, snapshots).astype(int)]
    cm = plt.cm.viridis
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.axhline(0, color="#334e68", lw=3)
    for k, i in enumerate(idx):
        col = cm(k / (snapshots - 1))
        ax.add_patch(Arc((0, 0), 2 * res["true_c"][i], 2 * res["true_a"][i], theta1=180, theta2=360,
                         color=col, lw=2.2))
        ax.add_patch(Arc((0, 0), 2 * res["ekf_c"][i], 2 * res["ekf_a"][i], theta1=180, theta2=360,
                         color="k", lw=1, ls="--"))
        ax.text(0, -res["true_a"][i] - 0.15, f"{int(res['cycles'][i]):,}", ha="center", va="top",
                fontsize=8, color=col)
    ax.plot([], [], color="k", ls="--", lw=1, label="EKF estimate")
    ax.plot([], [], color=cm(0.5), lw=2.2, label="true crack front (colour = cycles)")
    ax.set_xlim(-res["true_c"][idx].max() * 1.1, res["true_c"][idx].max() * 1.1)
    ax.set_ylim(-res["true_a"][idx].max() * 1.2, 0.8)
    ax.set_aspect("equal"); ax.set_xlabel("surface length [mm]"); ax.set_ylabel("depth [mm]")
    ax.set_title("Crack front growth up to failure (surface at top)"); ax.legend(loc="lower right")
    return _save(fig, path)


def plot_uncertainty(res, path):
    plt = _plt()
    n, a, s = res["cycles"], res["ekf_a"], res["std_a"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    ax1.fill_between(n, a - 2 * s, a + 2 * s, color="#0284c7", alpha=0.25, label="EKF ±2σ")
    ax1.plot(n, a, color="#0284c7", lw=2, label="EKF estimate")
    ax1.plot(n, res["true_a"], "k--", label="truth")
    ax1.set_xlabel("Load cycles N"); ax1.set_ylabel("Crack depth a [mm]")
    ax1.set_title("Filter confidence"); ax1.legend(); ax1.grid(alpha=0.3)
    err = res["ekf_a"] - res["true_a"]
    ax2.plot(n, err, color="#7c3aed", lw=1.8, label="EKF error")
    ax2.plot(n, res["naive_a"] - res["true_a"], ".", color="#e11d48", alpha=0.5, label="unfiltered error")
    ax2.fill_between(n, -2 * s, 2 * s, color="#0284c7", alpha=0.15, label="±2σ band")
    ax2.axhline(0, color="k", lw=0.8)
    ax2.set_xlabel("Load cycles N"); ax2.set_ylabel("error [mm]")
    ax2.set_title("Estimation error"); ax2.legend(); ax2.grid(alpha=0.3)
    return _save(fig, path)


def plot_life_map(path):
    """How operating conditions change cycles-to-failure."""
    from . import physics as ph
    plt = _plt()
    s_vals = np.linspace(*cfg.STRESS_RANGE, 21)
    t_vals = np.linspace(*cfg.TEMP_RANGE, 21)
    ss, tt = np.meshgrid(s_vals, t_vals)
    life = ph.life_to_failure(ss.ravel(), np.full(ss.size, cfg.OP_FILLET), tt.ravel(),
                              n_max=300_000, dn=500).reshape(ss.shape)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))
    cs = ax1.contourf(ss, tt, life / 1000.0, levels=14, cmap="viridis")
    fig.colorbar(cs, ax=ax1, label="life [thousand cycles]")
    ax1.plot(cfg.OP_STRESS, cfg.OP_TEMP, "r*", ms=14, label="nominal point")
    ax1.set_xlabel("nominal stress [MPa]"); ax1.set_ylabel("temperature delta [°C]")
    ax1.set_title(f"Cycles to failure (fillet {cfg.OP_FILLET} mm)"); ax1.legend()
    for r, col in zip((2.5, 3.5, 4.5), ("#dc2626", "#0284c7", "#059669")):
        lf = ph.life_to_failure(s_vals, np.full_like(s_vals, r), np.full_like(s_vals, cfg.OP_TEMP),
                                n_max=300_000, dn=500)
        ax2.plot(s_vals, lf / 1000.0, color=col, lw=2, label=f"fillet {r} mm")
    ax2.set_yscale("log"); ax2.set_xlabel("nominal stress [MPa]"); ax2.set_ylabel("life [thousand cycles]")
    ax2.set_title(f"Life vs stress (ΔT = {cfg.OP_TEMP:.0f} °C)"); ax2.grid(alpha=0.3, which="both"); ax2.legend()
    return _save(fig, path)


def plot_growth_curves(path):
    from . import physics as ph
    plt = _plt()
    grid = np.arange(0, 100_001, 500.0)
    stresses = [200.0, 225.0, 245.0, 270.0, 290.0]
    traj = ph.integrate_growth(stresses, [cfg.OP_FILLET] * 5, [cfg.OP_TEMP] * 5, grid)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    for j, s in enumerate(stresses):
        a = traj[:, j, 0]
        ax1.plot(grid, np.minimum(a, 8), lw=2, label=f"{s:.0f} MPa")
        rate_a, _ = ph.growth_rates(traj[:, j, 0], traj[:, j, 1], s, cfg.OP_FILLET, cfg.OP_TEMP)
        ax2.loglog(ph.stress_intensity(traj[:, j, 0], traj[:, j, 1], s, cfg.OP_FILLET)[0][:-1][a[:-1] < 7],
                   rate_a[:-1][a[:-1] < 7], lw=2, label=f"{s:.0f} MPa")
    ax1.axhline(cfg.A_CRIT, color="r", ls=":"); ax1.set_ylim(0.8, 8)
    ax1.set_xlabel("Load cycles N"); ax1.set_ylabel("crack depth a [mm]")
    ax1.set_title("Crack growth at different stress levels"); ax1.legend(); ax1.grid(alpha=0.3)
    ax2.set_xlabel("ΔK_a [MPa√m]"); ax2.set_ylabel("da/dN [mm/cycle]")
    ax2.set_title("Paris law: straight line of slope m = 3 on log-log axes"); ax2.legend(); ax2.grid(alpha=0.3, which="both")
    return _save(fig, path)


def plot_dataset(dataset, path):
    plt = _plt()
    d = dataset["data"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    sc = ax1.scatter(d["N"], d["a"], c=d["stress"], s=14, cmap="plasma")
    fig.colorbar(sc, ax=ax1, label="stress [MPa]")
    ax1.set_xlabel("Load cycles N"); ax1.set_ylabel("crack depth a [mm]")
    ax1.set_title(f"Training data ({len(d['N'])} labelled samples)")
    ax2.scatter(d["stress"], d["temp"], c=d["fillet"], s=14, cmap="cividis")
    ax2.scatter(dataset["colloc"]["stress"], dataset["colloc"]["temp"], s=4, color="grey", alpha=0.4,
                label="collocation points")
    ax2.set_xlabel("stress [MPa]"); ax2.set_ylabel("temperature delta [°C]")
    ax2.set_title("Operating-envelope coverage (colour = fillet radius)"); ax2.legend()
    return _save(fig, path)


def plot_training_history(history, path):
    plt = _plt()
    h = np.array(history)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.semilogy(h[:, 0], label="total"); ax.semilogy(h[:, 1], label="data"); ax.semilogy(h[:, 2], label="physics")
    ax.set_xlabel("epoch"); ax.set_ylabel("loss"); ax.set_title("PINN training"); ax.legend(); ax.grid(alpha=0.3)
    return _save(fig, path)


def plot_twin_dashboard(res, path):
    """Twin 'control-room' view: state estimate, remaining life with alert bands, status strip."""
    plt = _plt()
    n = res["cycles"]
    colors = {"OK": "#16a34a", "WARNING": "#f59e0b", "CRITICAL": "#dc2626"}
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(10, 8), sharex=True,
                                        gridspec_kw={"height_ratios": [3, 3, 0.6]})
    ax1.fill_between(n, res["ekf_a"] - 2 * res["std_a"], res["ekf_a"] + 2 * res["std_a"],
                     color="#0284c7", alpha=0.25)
    ax1.plot(n, res["ekf_a"], color="#0284c7", lw=2, label="twin estimate of crack depth (±2σ)")
    ax1.axhline(cfg.A_CRIT, color="#dc2626", ls=":", label="critical depth")
    ax1.set_ylabel("a [mm]"); ax1.legend(loc="upper left"); ax1.grid(alpha=0.3)
    ax1.set_title("Digital twin dashboard")
    ax2.axhspan(0, cfg.RUL_CRITICAL, color="#dc2626", alpha=0.15)
    ax2.axhspan(cfg.RUL_CRITICAL, cfg.RUL_WARNING, color="#f59e0b", alpha=0.15)
    ax2.plot(n, res["rul_est"], color="#059669", lw=2.2, label="forecast remaining life")
    ax2.set_ylabel("RUL [cycles]"); ax2.legend(loc="upper right"); ax2.grid(alpha=0.3)
    width = np.median(np.diff(n)) if len(n) > 1 else 1000.0
    for x, st in zip(n, res["status"]):
        ax3.barh(0, width, left=x - width / 2, color=colors[st], height=1)
    ax3.set_yticks([]); ax3.set_xlabel("Load cycles N")
    ax3.set_xlim(n[0] - width / 2, n[-1] + width / 2)
    for st, col in colors.items():
        ax3.bar(0, 0, color=col, label=st)
    ax3.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.9), frameon=False)
    return _save(fig, path)


def make_all_figures(res, dataset, out_dir, history=None):
    out = []
    j = lambda n: os.path.join(out_dir, n)       # noqa: E731
    out.append(plot_geometry(j("01_geometry.png")))
    out.append(plot_dataset(dataset, j("02_training_data.png")))
    out.append(plot_growth_curves(j("03_growth_curves.png")))
    out.append(plot_life_map(j("04_life_map.png")))
    out.append(plot_crack_shape_evolution(res, j("05_crack_shape_evolution.png")))
    out.append(plot_uncertainty(res, j("06_filter_uncertainty.png")))
    out.append(plot_twin_dashboard(res, j("08_twin_dashboard.png")))
    if history is not None:
        out.append(plot_training_history(history, j("07_pinn_training.png")))
    return out


def plot_paris_fit(dk, dadn, fit, path, title="Paris-law fit", stand_in=False):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.loglog(dk, dadn, "o", ms=4, alpha=0.6, color="#0284c7", label="data")
    xs = np.logspace(np.log10(dk.min()), np.log10(dk.max()), 50)
    ax.loglog(xs, fit["C"] * xs ** fit["m"], color="#dc2626", lw=2,
              label=f"fit: m = {fit['m']:.2f}, C = {fit['C']:.2e}, R² = {fit['r2']:.3f}")
    ax.set_xlabel("ΔK [MPa√m]"); ax.set_ylabel("da/dN [mm/cycle]")
    ax.set_title(title + ("  (STAND-IN DATA, not real)" if stand_in else ""))
    ax.grid(alpha=0.3, which="both"); ax.legend()
    return _save(fig, path)
