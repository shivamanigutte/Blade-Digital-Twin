# Changelog

## 0.2.0: cleanup and fixes

Rebuilt from the original scripts. Problems found and fixed:

**Would not run**
- `__file__`, `__init__`, `__name__ == "__main__"` and `**` exponents had lost their underscores/asterisks
  (the Von Mises formula read `(sxx - syy)2`), so several files raised errors.
- Cross-module imports relied on `sys.path` hacks; now a proper `bladetwin` package.
- `requirements` listed Streamlit with no app; removed. `meshio` and `pandas` were missing; added.

**Geometry / mesh / FEA**
- The crack cutter sat outside the block (it extruded away from the front face), so it removed nothing.
  It is now a thin elliptical disc normal to the load direction, centred on the surface.
- The two grooves were different shapes (one V, one rectangular). They are now mirrored dovetail-style grooves.
- Fillets could fail silently in OpenCascade; now retried with a smaller radius and reported.
- Mesh size was also being driven by boundary/curvature settings; those are switched off so the refinement field controls it.
- The deck referenced node/element sets (`Nall`, `Eall`, `Volume1`) that were never defined, and relied on the
  Gmsh exporter. The deck is now written directly with its own sets and explicit tet10 ordering.
- Steady-state step changed to the uncoupled thermal-then-structural form, which is more robust in CalculiX.
- Root/tip node selection used a 0.5 mm tolerance that caught fillet nodes; now only the flat faces.
- The results CSV used a fake `range()` element id; it now keeps the real element and integration-point ids.

**Physics / ML**
- Training data came from one closed-form formula while the physics loss enforced a different growth law
  in different units (about 1000x apart), so the two terms fought. Data now comes from integrating the same law.
- The temperature factor differed between data (`exp(0.0012 (T-400))`) and physics (`exp(0.0015 T)`).
- Raw inputs (N up to 60,000) saturated the tanh layers; inputs are now normalised inside the model.
- Physics residuals (~1e-4 mm/cycle) were negligible next to the data loss; they are now scaled to O(1).
- Initial condition a(0)=a0, c(0)=c0 is enforced exactly by construction.
- Newman–Raju aspect ratio was capped at 1.5 although the formula is only valid for a/c <= 1; now capped at 1.
- Training was 250 epochs at a fixed learning rate; now 3000 by default with decay, plus a validation set.

**Kalman filter / RUL**
- The filter predicted one step ahead of the measurement it then used (off-by-one in time).
- Sensor noise was passed as a variance (0.05) while the simulated noise had std 0.03; R is now built from std devs.
- The "true" observation assumed `c = 1.75 a`; it now uses the true simulated `c`.
- The transition Jacobian was `I + 1e-3`; it now comes from the Paris-law rates. Covariance uses the Joseph form.
- RUL was an average-growth-rate guess that blew up at cycle 0; it now integrates the Paris law forward.
- The "noisy sensor estimate" was just truth plus random noise; it is now an actual inversion of the strain reading.
- Global `np.random.seed` replaced by seeded generators.
