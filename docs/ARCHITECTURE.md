# How the pieces fit together

```
config.py ──► cad.py ──► mesh.py ──► fea.py ──► (CalculiX)      geometry → mesh → deck → stresses
    │
    └──────► physics.py ──► pinn.py  ──┐
                  │                    ├──► twin.py (+ ekf.py) ──► viz.py ──► docs/*.png, results/metrics.json
                  └────────────────────┘
```

## One source of truth for the physics
`physics.py` holds the stress-intensity function, the coupled Paris law and an RK4 integrator.
The synthetic training data is produced by integrating that law, `pinn.py` enforces the same law
as its physics loss (a TensorFlow twin of the same function, checked against the NumPy one in
`tests/test_pinn.py`), and the Kalman filter uses it for its Jacobian and for RUL forecasting.

## Data flow in the digital twin
1. A "real" blade is simulated by integrating the Paris law at the operating point.
2. Two noisy synthetic sensors (strain ratio, frequency shift) observe the hidden state `[a, c]`.
3. The EKF predicts with the growth model (the PINN, or the integrator as a fallback),
   then corrects with each sensor reading.
4. RUL is forecast by integrating the Paris law forward from the filtered state until `a` reaches `A_CRIT`.

## Units
Crack sizes in mm, stress in MPa, stress intensity in MPa·√m, growth rate in mm/cycle, temperatures in °C.
The CalculiX deck uses mm – tonne – s – N – MPa.

## Where the model is simplified (on purpose)
- Newman–Raju style SIF with a crude fillet Kt, no finite-thickness correction
- Paris constants are calibrated to a demo life, not measured
- Sensor models are illustrative surrogates
- FEA deck uses room-temperature Inconel 718 properties
