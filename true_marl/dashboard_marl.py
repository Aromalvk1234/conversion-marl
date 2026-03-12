import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import os
import time
from scipy.signal import savgol_filter

st.set_page_config(layout="wide", page_title="MATD3 True MARL Dashboard")

st.title("Decentralized MATD3 Controller (Heater vs Cooler)")

st.markdown("""
<style>
    .reportview-container { background: #0e1117 }
    h1 { color: #ffffff; }
</style>
""", unsafe_allow_html=True)

csv_path = "../marl_trajectory.csv"
optimal_path = "../optimal_marl_trajectory.csv"
metrics_path = "../marl_episode_metrics.csv"

st.sidebar.title("Dashboard Controls")
show_current = st.sidebar.checkbox("Show Current Training", value=True)
show_optimal = st.sidebar.checkbox("Show Optimal Run", value=True)

placeholder = st.empty()

iteration = 0
while True:
    iteration += 1
    try:
        df_current = pd.DataFrame()
        df_optimal = pd.DataFrame()
        has_data = False
        
        if show_current and os.path.exists(csv_path):
            df_current = pd.read_csv(csv_path)
            if not df_current.empty: has_data = True
                
        if show_optimal and os.path.exists(optimal_path):
            df_optimal = pd.read_csv(optimal_path)
            if not df_optimal.empty: has_data = True
                
        if not has_data:
            with placeholder.container():
                st.info("### 🔄 System Status: Initializing 2-Hour Training Run")
                st.warning("""
                **Waiting for data logs...**
                
                The simulation has been extended to **2 hours (14,400 steps)**. 
                Data files (`marl_trajectory.csv`) are generated at the **completion** of the first episode.
                
                *   **Current Mode:** Extended S-Curve Optimization
                *   **Expected duration per episode:** ~5-10 minutes of wall-clock time.
                
                Please keep this page open; it will auto-populate as soon as the first trajectory is flushed to disk.
                """)
                if st.button("Manual Refresh", key=f"refresh_{iteration}"):
                    st.rerun()
            time.sleep(5)
            continue
            
        with placeholder.container():
            col1, col2 = st.columns(2)
            
            with col1:
                # 1. Temperature Tracking (Cooler Agent KPI)
                fig_temp = go.Figure()
                if not df_current.empty:
                    fig_temp.add_trace(go.Scatter(x=df_current['step'], y=df_current['Tr'], mode='lines', name='Current Tr', line=dict(color='#00ffcc')))
                if not df_optimal.empty:
                    fig_temp.add_trace(go.Scatter(x=df_optimal['step'], y=df_optimal['Tr'], mode='lines', name='Optimal Tr', line=dict(dash='dot', color='#ffffff')))
                # Safe limits lines
                fig_temp.add_hline(y=75, line_dash="dash", line_color="red", annotation_text="Max 75C")
                fig_temp.add_hline(y=40, line_dash="dash", line_color="blue", annotation_text="Min 40C")
                fig_temp.update_layout(title="Cooling Agent: Temp Bounding", xaxis_title="Steps", yaxis_title="Temperature (°C)", template="plotly_dark")
                st.plotly_chart(fig_temp, width='stretch', key=f't_{iteration}')
                
                # 3a. Coolant Control (Smoothed)
                fig_coolant = go.Figure()
                if not df_current.empty:
                    coolant_raw = df_current['Fc'] * 100 / 0.75
                    w_len = min(51, len(coolant_raw) if len(coolant_raw) % 2 != 0 else len(coolant_raw) - 1)
                    w_len = max(3, w_len) # Ensure at least 3 for polyorder 2
                    
                    if len(coolant_raw) >= 3:
                        coolant_smooth = savgol_filter(coolant_raw, window_length=w_len, polyorder=2)
                        fig_coolant.add_trace(go.Scatter(x=df_current['step'], y=coolant_raw, mode='lines', name='Raw Coolant (%)', line=dict(color='rgba(0, 0, 255, 0.2)')))
                        fig_coolant.add_trace(go.Scatter(x=df_current['step'], y=coolant_smooth, mode='lines', name='Smooth Coolant (%)', line=dict(color='blue')))
                    else:
                        fig_coolant.add_trace(go.Scatter(x=df_current['step'], y=coolant_raw, mode='lines', name='Coolant (%)', line=dict(color='blue')))
                fig_coolant.update_layout(title="Cooling Agent: Control Action", xaxis_title="Steps", yaxis_title="Coolant Flow (%)", template="plotly_dark")
                st.plotly_chart(fig_coolant, width='stretch', key=f'c_cool_{iteration}')
                
                # 3b. Heater Control (Smoothed)
                fig_heater = go.Figure()
                if not df_current.empty:
                    heater_raw = (df_current['Heater_mA'] - 4.0) / 16.0 * 100
                    w_len = min(51, len(heater_raw) if len(heater_raw) % 2 != 0 else len(heater_raw) - 1)
                    w_len = max(3, w_len)
                    
                    if len(heater_raw) >= 3:
                        heater_smooth = savgol_filter(heater_raw, window_length=w_len, polyorder=2)
                        fig_heater.add_trace(go.Scatter(x=df_current['step'], y=heater_raw, mode='lines', name='Raw Heater (%)', line=dict(color='rgba(255, 0, 0, 0.2)')))
                        fig_heater.add_trace(go.Scatter(x=df_current['step'], y=heater_smooth, mode='lines', name='Smooth Heater (%)', line=dict(color='red')))
                    else:
                        fig_heater.add_trace(go.Scatter(x=df_current['step'], y=heater_raw, mode='lines', name='Heater (%)', line=dict(color='red')))
                fig_heater.update_layout(title="Heating Agent: Control Action", xaxis_title="Steps", yaxis_title="Heater Power (%)", template="plotly_dark")
                st.plotly_chart(fig_heater, width='stretch', key=f'c_heat_{iteration}')

            with col2:
                # 2. Conversion Rates (Heating Agent KPI)
                fig_conv = go.Figure()
                if not df_current.empty:
                    fig_conv.add_trace(go.Scatter(x=df_current['step'], y=df_current['Ideal_Conversion']*100, mode='lines', name='Ideal Conversion (%)', line=dict(dash='dash', color='white')))
                    fig_conv.add_trace(go.Scatter(x=df_current['step'], y=df_current['Actual_Conversion']*100, mode='lines', name='Current Actual (%)', line=dict(color='#ff9900')))
                elif not df_optimal.empty:
                    fig_conv.add_trace(go.Scatter(x=df_optimal['step'], y=df_optimal['Ideal_Conversion']*100, mode='lines', name='Ideal Conversion (%)', line=dict(dash='dash', color='white')))
                if not df_optimal.empty:
                    fig_conv.add_trace(go.Scatter(x=df_optimal['step'], y=df_optimal['Actual_Conversion']*100, mode='lines', name='Optimal Actual (%)', line=dict(dash='dot', color='gold')))
                fig_conv.update_layout(title="Heating Agent: Conversion Target", xaxis_title="Steps", yaxis_title="Conversion (%)", template="plotly_dark")
                st.plotly_chart(fig_conv, width='stretch', key=f'cv_{iteration}')

                # 2.5 Concentration Tracking Error (Episode Progression)
                if os.path.exists(metrics_path):
                    df_metrics_err = pd.read_csv(metrics_path)
                    
                    fig_error = go.Figure()
                    fig_error.add_trace(go.Scatter(x=df_metrics_err['episode'], y=df_metrics_err['mae']*100, mode='lines', name='Episode MAE (%)', line=dict(color='red')))
                    fig_error.update_layout(title="Agent Accuracy (Mean Absolute Error by Episode)", xaxis_title="Episode", yaxis_title="MAE (% — lower is better)", template="plotly_dark")
                    st.plotly_chart(fig_error, width='stretch', key=f'err_{iteration}')
                    
                    # Steps survived per episode
                    if 'steps_survived' in df_metrics_err.columns:
                        fig_steps = go.Figure()
                        fig_steps.add_trace(go.Bar(x=df_metrics_err['episode'], y=df_metrics_err['steps_survived'],
                                                   name='Steps Survived', marker_color='#00ccff'))
                        fig_steps.add_hline(y=14400, line_dash='dash', line_color='gold', annotation_text='Max Steps (14400)')
                        fig_steps.update_layout(title="Episode Survival Length (higher = better)", xaxis_title="Episode", yaxis_title="Steps", template="plotly_dark")
                        st.plotly_chart(fig_steps, width='stretch', key=f'surv_{iteration}')

                # 4. Agent Independent Rewards Metric
                if os.path.exists(metrics_path):
                    df_metrics = pd.read_csv(metrics_path)
                    
                    # Line Plot for Episode Progression
                    fig_rwd = go.Figure()
                    fig_rwd.add_trace(go.Scatter(x=df_metrics['episode'], y=df_metrics['H_reward'], mode='lines', name='Heater Reward', line=dict(color='#ff6666')))
                    fig_rwd.add_trace(go.Scatter(x=df_metrics['episode'], y=df_metrics['C_reward'], mode='lines', name='Cooler Reward', line=dict(color='#66ccff')))
                    fig_rwd.update_layout(title="Independent Agent Reward Progression", xaxis_title="Episode", yaxis_title="Reward", template="plotly_dark")
                    st.plotly_chart(fig_rwd, width='stretch', key=f'rw_{iteration}')
                    
                    # 5. Pareto Front: Heater vs Cooler Performance
                    fig_pareto = go.Figure()
                    fig_pareto.add_trace(go.Scatter(x=df_metrics['C_reward'], y=df_metrics['H_reward'], mode='markers+lines', 
                                                    name='Pareto Trajectory',
                                                    marker=dict(size=4, color=df_metrics['episode'], colorscale='viridis', showscale=True, colorbar=dict(title="Episode")),
                                                    line=dict(color='rgba(255,255,255,0.2)', width=1.0)))
                    fig_pareto.update_layout(title="Pareto Front (Cooler vs Heater Rewards)", xaxis_title="Cooler Agent Reward", yaxis_title="Heater Agent Reward", template="plotly_dark")
                    st.plotly_chart(fig_pareto, use_container_width=True, key=f'pareto_{iteration}')
                
    except Exception as e:
        with placeholder.container():
            st.error(f"Error reading data: {e}")
            
    time.sleep(2)
