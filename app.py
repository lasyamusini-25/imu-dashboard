import os
import time
import math
from typing import Optional

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from scipy.fft import rfft, rfftfreq

CSV_PATH = os.path.join(os.path.dirname(__file__), "imu_20250902_155059.csv")

# Column names discovered from the file header
COL_TIME_ISO = "t_wall_iso"
COL_TIME_S = "t_wall_s"
COL_MONO_S = "t_monotonic_s"
COL_TEMP = "temp_degC"
COL_AX = "ax_g"
COL_AY = "ay_g"
COL_AZ = "az_g"
COL_A_MAG = "|a|_g"
COL_GX = "gx_dps"
COL_GY = "gy_dps"
COL_GZ = "gz_dps"
COL_ROLL = "roll_deg"
COL_PITCH = "pitch_deg"

NUMERIC_COLUMNS = [
    COL_TIME_S, COL_MONO_S, COL_TEMP,
    COL_AX, COL_AY, COL_AZ, COL_A_MAG,
    COL_GX, COL_GY, COL_GZ,
    COL_ROLL, COL_PITCH,
]

@st.cache_data(show_spinner=False)
def read_csv_head(path: str, n_rows: int = 1000) -> pd.DataFrame:
    try:
        df = pd.read_csv(path, nrows=n_rows)
        return df
    except Exception:
        return pd.DataFrame()

@st.cache_data(show_spinner=False)
def read_csv_tail(path: str, n_rows: int) -> pd.DataFrame:
    try:
        # Efficient tail read by counting rows first
        total_rows = sum(1 for _ in open(path, "r", encoding="utf-8", errors="ignore")) - 1
        skip = max(0, total_rows - n_rows)
        df = pd.read_csv(path, skiprows=range(1, skip + 1))
        return df
    except Exception:
        return pd.DataFrame()


def coerce_numeric(df: pd.DataFrame) -> pd.DataFrame:
    for col in NUMERIC_COLUMNS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def make_time_index(df: pd.DataFrame, time_col: str) -> pd.DataFrame:
    if time_col in df.columns:
        df = df.copy()
        df[time_col] = pd.to_numeric(df[time_col], errors="coerce")
        df = df.dropna(subset=[time_col])
        df = df.sort_values(time_col)
        return df
    return df


def accel_3d_figure(df: pd.DataFrame, sample_window: int, show_unit_sphere: bool) -> go.Figure:
    fig = go.Figure()
    # 3D scatter of acceleration vectors
    fig.add_trace(
        go.Scatter3d(
            x=df[COL_AX], y=df[COL_AY], z=df[COL_AZ],
            mode="markers",
            marker=dict(size=2, color=df[COL_A_MAG], colorscale="Viridis", opacity=0.7),
            name="Accel cloud (g)",
        )
    )
    # Latest vector as arrow
    if len(df) > 0:
        latest = df.iloc[-1]
        fig.add_trace(
            go.Cone(
                x=[0.0], y=[0.0], z=[0.0],
                u=[latest[COL_AX]], v=[latest[COL_AY]], w=[latest[COL_AZ]],
                sizemode="absolute", sizeref=0.2, anchor="tail",
                colorscale=[[0, "#ff4136"], [1, "#ff4136"]], showscale=False,
                name="Latest a⃗",
            )
        )
    # Unit sphere for gravity reference
    if show_unit_sphere:
        phi = np.linspace(0, np.pi, 40)
        theta = np.linspace(0, 2 * np.pi, 80)
        phi, theta = np.meshgrid(phi, theta)
        x = np.sin(phi) * np.cos(theta)
        y = np.sin(phi) * np.sin(theta)
        z = np.cos(phi)
        fig.add_trace(
            go.Surface(x=x, y=y, z=z, opacity=0.15, showscale=False, colorscale=[[0, "#888"], [1, "#bbb"]], name="Unit sphere")
        )
    fig.update_layout(
        scene=dict(
            xaxis_title="ax (g)", yaxis_title="ay (g)", zaxis_title="az (g)",
            aspectmode="cube",
        ),
        margin=dict(l=0, r=0, t=30, b=0),
        legend=dict(orientation="h"),
    )
    return fig


def gyro_3d_figure(df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter3d(
            x=df[COL_GX], y=df[COL_GY], z=df[COL_GZ],
            mode="markers",
            marker=dict(size=2, color=np.linalg.norm(df[[COL_GX, COL_GY, COL_GZ]].values, axis=1),
                        colorscale="Plasma", opacity=0.7),
            name="Gyro cloud (dps)",
        )
    )
    if len(df) > 0:
        latest = df.iloc[-1]
        fig.add_trace(
            go.Cone(
                x=[0.0], y=[0.0], z=[0.0],
                u=[latest[COL_GX]], v=[latest[COL_GY]], w=[latest[COL_GZ]],
                sizemode="absolute", sizeref=2.0, anchor="tail",
                colorscale=[[0, "#2ecc40"], [1, "#2ecc40"]], showscale=False,
                name="Latest ω⃗",
            )
        )
    fig.update_layout(
        scene=dict(
            xaxis_title="gx (dps)", yaxis_title="gy (dps)", zaxis_title="gz (dps)",
            aspectmode="cube",
        ),
        margin=dict(l=0, r=0, t=30, b=0),
        legend=dict(orientation="h"),
    )
    return fig


def timeseries_figure(df: pd.DataFrame, x_col: str, y_cols: list[str], title: str, y_title: str) -> go.Figure:
    fig = go.Figure()
    for col in y_cols:
        if col in df.columns:
            fig.add_trace(go.Scatter(x=df[x_col], y=df[col], mode="lines", name=col))
    fig.update_layout(
        title=title,
        xaxis_title=x_col,
        yaxis_title=y_title,
        margin=dict(l=0, r=0, t=30, b=0),
        legend=dict(orientation="h"),
    )
    return fig


def cross_plot(df: pd.DataFrame, x_col: str, y_col: str, color_col: Optional[str] = None, title: str = "") -> go.Figure:
    color = None
    colorscale = None
    if color_col and color_col in df.columns:
        color = df[color_col]
        colorscale = "Viridis"
    fig = go.Figure(
        data=[go.Scatter(
            x=df[x_col], y=df[y_col], mode="markers", marker=dict(size=4, color=color, colorscale=colorscale, opacity=0.7)
        )]
    )
    fig.update_layout(title=title, xaxis_title=x_col, yaxis_title=y_col, margin=dict(l=0, r=0, t=30, b=0))
    return fig


def simple_fft(df: pd.DataFrame, time_col: str, y_col: str) -> go.Figure:
    if len(df) < 8:
        return go.Figure()
    t = df[time_col].values
    y = df[y_col].values
    # Estimate uniform sampling by interpolating to uniform grid
    t0, t1 = float(t[0]), float(t[-1])
    if t1 <= t0:
        return go.Figure()
    n_uniform = min(4096, len(df))
    t_uniform = np.linspace(t0, t1, n_uniform)
    y_uniform = np.interp(t_uniform, t, y)
    dt = (t_uniform[-1] - t_uniform[0]) / (len(t_uniform) - 1)
    yf = np.abs(rfft(y_uniform))
    xf = rfftfreq(len(t_uniform), dt)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=xf, y=yf, mode="lines"))
    fig.update_layout(title=f"FFT of {y_col}", xaxis_title="Frequency (Hz)", yaxis_title="Amplitude", margin=dict(l=0, r=0, t=30, b=0))
    return fig


def main():
    st.set_page_config(page_title="IMU Live Dashboard", layout="wide")
    st.title("IMU Live Dashboard")
    st.caption("Live visualizations: 2D and 3D from streaming CSV")

    if not os.path.exists(CSV_PATH):
        st.error(f"CSV not found: {CSV_PATH}")
        st.stop()

    with st.sidebar:
        st.header("Controls")
        tail_rows = st.number_input("Tail rows", min_value=200, max_value=200000, value=5000, step=100)
        refresh_s = st.number_input("Refresh every (s)", min_value=0.2, max_value=10.0, value=1.0, step=0.2)
        time_axis = st.selectbox("Time axis", options=[COL_MONO_S, COL_TIME_S], index=0)
        show_unit_sphere = st.checkbox("Show unit sphere (accel 3D)", value=True)
        fft_signal = st.selectbox("FFT signal", options=[COL_AX, COL_AY, COL_AZ, COL_GX, COL_GY, COL_GZ], index=0)

    placeholder_metrics = st.empty()
    tabs = st.tabs(["Overview", "2D", "3D Accel", "3D Gyro", "Cross/FFT"])

    # Auto-refresh handled via st.rerun at the end of the script

    @st.cache_data(show_spinner=False, ttl=1.0)
    def load_data_cached(n_rows: int) -> pd.DataFrame:
        df_local = read_csv_tail(CSV_PATH, n_rows)
        df_local = coerce_numeric(df_local)
        df_local = df_local.dropna(subset=[time_axis, COL_AX, COL_AY, COL_AZ, COL_GX, COL_GY, COL_GZ], how="any")
        df_local = make_time_index(df_local, time_axis)
        return df_local

    # No experimental memo usage; caching handled by @st.cache_data

    df = load_data_cached(int(tail_rows))

    if df.empty:
        st.warning("No data yet. Waiting for CSV to receive data...")
        time.sleep(0.5)
        st.rerun()

    # Metrics
    latest = df.iloc[-1]
    with placeholder_metrics.container():
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Temp (°C)", f"{latest[COL_TEMP]:.2f}")
        c2.metric("|a| (g)", f"{latest[COL_A_MAG]:.3f}")
        c3.metric("Roll (deg)", f"{latest[COL_ROLL]:.2f}")
        c4.metric("Pitch (deg)", f"{latest[COL_PITCH]:.2f}")

    # Overview tab
    with tabs[0]:
        c1, c2 = st.columns(2)
        with c1:
            fig_a = timeseries_figure(df, time_axis, [COL_AX, COL_AY, COL_AZ, COL_A_MAG], "Acceleration (g)", "g")
            st.plotly_chart(fig_a, use_container_width=True)
        with c2:
            fig_g = timeseries_figure(df, time_axis, [COL_GX, COL_GY, COL_GZ], "Gyroscope (dps)", "dps")
            st.plotly_chart(fig_g, use_container_width=True)

    # 2D tab
    with tabs[1]:
        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Acceleration time series")
            st.plotly_chart(timeseries_figure(df, time_axis, [COL_AX, COL_AY, COL_AZ], "Accel", "g"), use_container_width=True)
            st.plotly_chart(timeseries_figure(df, time_axis, [COL_A_MAG], "|a| magnitude", "g"), use_container_width=True)
        with c2:
            st.subheader("Gyroscope time series")
            st.plotly_chart(timeseries_figure(df, time_axis, [COL_GX, COL_GY, COL_GZ], "Gyro", "dps"), use_container_width=True)
            st.plotly_chart(timeseries_figure(df, time_axis, [COL_TEMP, COL_ROLL, COL_PITCH], "Temp/Roll/Pitch", "units"), use_container_width=True)

    # 3D accel tab
    with tabs[2]:
        st.subheader("3D Acceleration vectors")
        st.plotly_chart(accel_3d_figure(df, sample_window=int(tail_rows), show_unit_sphere=show_unit_sphere), use_container_width=True)

    # 3D gyro tab
    with tabs[3]:
        st.subheader("3D Gyroscope vectors")
        st.plotly_chart(gyro_3d_figure(df), use_container_width=True)

    # Cross/FFT tab
    with tabs[4]:
        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Cross plots")
            st.plotly_chart(cross_plot(df, COL_AX, COL_AY, color_col=COL_A_MAG, title="ay vs ax (colored by |a|)"), use_container_width=True)
            st.plotly_chart(cross_plot(df, COL_GX, COL_GY, color_col=None, title="gy vs gx"), use_container_width=True)
        with c2:
            st.subheader("FFT")
            st.plotly_chart(simple_fft(df.tail(4000), time_axis, fft_signal), use_container_width=True)

    # Auto refresh via empty wait; Streamlit can't sleep-and-refresh in place, so we rerun
    time.sleep(float(refresh_s))
    st.rerun()


if __name__ == "__main__":
    main()
