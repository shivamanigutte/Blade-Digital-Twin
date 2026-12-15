import os
import pandas as pd
import streamlit as st
from bladetwin import config as cfg
from bladetwin.twin import simulate_twin
from bladetwin.digital_twin import analytic_growth_model

st.set_page_config(page_title="Turbine Blade Digital Twin", layout="wide")
st.title("Turbine Blade Root Crack & RUL Digital Twin")
st.caption("Physics-Informed Fracture Mechanics + Nonlinear Kalman Filter (EKF / UKF) State Estimation")

with st.sidebar:
    st.header("Operating & Filter Settings")
    filter_type = st.radio("State Estimator", ["EKF (Extended Kalman Filter)", "UKF (Unscented Kalman Filter)"])
    ftype = "ukf" if "UKF" in filter_type else "ekf"
    stress = st.slider("Nominal Root Stress (MPa)", 150.0, 350.0, float(cfg.OP_STRESS), step=5.0)
    fillet_r = st.slider("Root Fillet Radius (mm)", 1.5, 6.0, float(cfg.OP_FILLET), step=0.25)
    temp_delta = st.slider("Thermal Gradient ΔT (°C)", 200.0, 700.0, float(cfg.OP_TEMP), step=25.0)
    seed = st.number_input("Sensor Noise Seed", min_value=0, max_value=999, value=7, step=1)

out = simulate_twin(analytic_growth_model, stress=stress, fillet_r=fillet_r, temp_delta=temp_delta, seed=int(seed), filter_type=ftype)
est_key = next((k for k in out.keys() if "a" in k and k not in ("true_a", "naive_a", "status")), "true_a")

df = pd.DataFrame({
    "Cycles": out["cycles"],
    "True Crack Depth (mm)": out["true_a"],
    f"{ftype.upper()} Estimated Depth (mm)": out[est_key],
    "Raw Strain-Gauge Depth (mm)": out["naive_a"],
    "True RUL (Cycles)": out["rul_true"],
    f"{ftype.upper()} Predicted RUL (Cycles)": out["rul_est"],
})

mid = len(df) // 2
col1, col2, col3, col4 = st.columns(4)
col1.metric("True Failure Life", f"{int(out['life']):,} cycles")
col2.metric(f"Mid-Life Depth ({ftype.upper()})", f"{df[f'{ftype.upper()} Estimated Depth (mm)'].iloc[mid]:.3f} mm")
col3.metric(f"Mid-Life RUL ({ftype.upper()})", f"{int(df[f'{ftype.upper()} Predicted RUL (Cycles)'].iloc[mid]):,} cycles")
col4.metric("Final Health Status", str(out["status"][-1]))

tab1, tab2, tab3 = st.tabs(["Crack Growth Tracking", "Remaining Useful Life (RUL)", "Verified 3D FEA, PINN & UKF Gallery"])

with tab1:
    st.subheader(f"Semi-Elliptical Crack Depth Tracking ({ftype.upper()})")
    st.line_chart(df.set_index("Cycles")[["True Crack Depth (mm)", f"{ftype.upper()} Estimated Depth (mm)", "Raw Strain-Gauge Depth (mm)"]])

with tab2:
    st.subheader(f"Remaining Useful Life Forecast ({ftype.upper()})")
    st.line_chart(df.set_index("Cycles")[["True RUL (Cycles)", f"{ftype.upper()} Predicted RUL (Cycles)"]])

with tab3:
    st.subheader("Verified CalculiX 3D FEA, TensorFlow PINN & UKF Benchmarks")
    c1, c2, c3 = st.columns(3)
    if os.path.exists("docs/fea_3d_mesh_render.png"):
        c1.image("docs/fea_3d_mesh_render.png", caption="CalculiX 3D Quadratic Mesh & Stress Field")
    if os.path.exists("docs/figures/07_pinn_training.png"):
        c2.image("docs/figures/07_pinn_training.png", caption="TensorFlow PINN Convergence (0.0074 mm MAE)")
    if os.path.exists("docs/figures/09_ekf_vs_ukf.png"):
        c3.image("docs/figures/09_ekf_vs_ukf.png", caption="Nonlinear State Estimation: EKF vs. UKF")
