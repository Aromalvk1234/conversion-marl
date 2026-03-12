import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import os
import time

st.set_page_config(layout="wide", page_title="Monomer Conversion Control Dashboard")

st.title("Ideal Monomer Conversion MARL Controller")

# Streamlit layout configuration
st.markdown("""
<style>
    .reportview-container {
        background: #0e1117
    }
    h1 {
        color: #ffffff;
    }
</style>
""", unsafe_allow_html=True)

csv_path = "conversion_trajectory_direct.csv"
optimal_path = "optimal_conversion_trajectory_direct.csv"
metrics_path = "episode_metrics_direct.csv"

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
            if not df_current.empty:
                has_data = True
                
        if show_optimal and os.path.exists(optimal_path):
            df_optimal = pd.read_csv(optimal_path)
            if not df_optimal.empty:
                has_data = True
                
        if not has_data:
            with placeholder.container():
                st.warning("Waiting for data files (conversion_trajectory.csv or optimal_conversion_trajectory.csv) to be generated and not empty...")
            time.sleep(2)
            continue
            
        with placeholder.container():
            st.subheader(f"Visualizing Data")
            
            col1, col2 = st.columns(2)
            
            with col1:
                # Plot 1: Setpoint vs Reactor Temperature (Tr)
                fig_temp = go.Figure()
                
                # Plot only Reactor Temperature (Tr) since T_ref is bypassed
                if not df_current.empty:
                    fig_temp.add_trace(go.Scatter(x=df_current['step'], y=df_current['Tr'], mode='lines', name='Current Reactor Temp (Tr)'))
                    
                if not df_optimal.empty:
                    fig_temp.add_trace(go.Scatter(x=df_optimal['step'], y=df_optimal['Tr'], mode='lines', name='Optimal Reactor Temp (Tr)', line=dict(dash='dot')))
                    
                fig_temp.update_layout(title="Temperature Tracking", xaxis_title="Steps", yaxis_title="Temperature (°C)", template="plotly_dark")
                st.plotly_chart(fig_temp, width='stretch', key=f'temp_chart_{iteration}')
                
                # Plot 3: Control Variables
                fig_controls = go.Figure()
                if not df_current.empty:
                    # Plot raw (unsafe) network outputs behind the safe shielded outputs
                    if 'Raw_Fc' in df_current.columns:
                        fig_controls.add_trace(go.Scatter(x=df_current['step'], y=df_current['Raw_Fc'] * 100 / 0.75, mode='lines', name='Raw NN Coolant (%)', line=dict(color='rgba(135, 206, 250, 0.3)')))
                        fig_controls.add_trace(go.Scatter(x=df_current['step'], y=(df_current['Raw_Heater_mA'] - 4.0) / 16.0 * 100, mode='lines', name='Raw NN Heater (%)', line=dict(color='rgba(255, 99, 71, 0.3)')))
                    
                    fig_controls.add_trace(go.Scatter(x=df_current['step'], y=df_current['Fc'] * 100 / 0.75, mode='lines', name='Safe Coolant Flow (%)', line=dict(color='blue')))
                    fig_controls.add_trace(go.Scatter(x=df_current['step'], y=(df_current['Heater_mA'] - 4.0) / 16.0 * 100, mode='lines', name='Safe Heater Power (%)', line=dict(color='red')))
                    
                if not df_optimal.empty:
                    fig_controls.add_trace(go.Scatter(x=df_optimal['step'], y=df_optimal['Fc'] * 100 / 0.75, mode='lines', name='Optimal Coolant Flow (%)', line=dict(dash='dot', color='cyan')))
                    fig_controls.add_trace(go.Scatter(x=df_optimal['step'], y=(df_optimal['Heater_mA'] - 4.0) / 16.0 * 100, mode='lines', name='Optimal Heater Power (%)', line=dict(dash='dot', color='orange')))
                fig_controls.update_layout(title="Control Actions (with Physics Shield)", xaxis_title="Steps", yaxis_title="Actuator Effort (%)", template="plotly_dark")
                st.plotly_chart(fig_controls, width='stretch', key=f'controls_chart_{iteration}')

            with col2:
                # Plot 2: Conversion Rates
                fig_conv = go.Figure()
                if not df_current.empty:
                    fig_conv.add_trace(go.Scatter(x=df_current['step'], y=df_current['Ideal_Conversion']*100, mode='lines', name='Ideal Conversion (%)', line=dict(dash='dash', color='white')))
                    fig_conv.add_trace(go.Scatter(x=df_current['step'], y=df_current['Actual_Conversion']*100, mode='lines', name='Current Actual Conv (%)'))
                elif not df_optimal.empty:
                    fig_conv.add_trace(go.Scatter(x=df_optimal['step'], y=df_optimal['Ideal_Conversion']*100, mode='lines', name='Ideal Conversion (%)', line=dict(dash='dash', color='white')))
                
                if not df_optimal.empty:
                    fig_conv.add_trace(go.Scatter(x=df_optimal['step'], y=df_optimal['Actual_Conversion']*100, mode='lines', name='Optimal Actual Conv (%)', line=dict(dash='dot')))
                fig_conv.update_layout(title="Monomer Conversion", xaxis_title="Steps", yaxis_title="Conversion (%)", template="plotly_dark")
                st.plotly_chart(fig_conv, width='stretch', key=f'conv_chart_{iteration}')

                # Plot 4: Concentration Tracking Error
                fig_error = go.Figure()
                if not df_current.empty:
                    error_val_cur = (df_current['Ideal_Conversion'] - df_current['Actual_Conversion']) * 100
                    fig_error.add_trace(go.Scatter(x=df_current['step'], y=error_val_cur, mode='lines', name='Current Conv. Error', line=dict(color='red')))
                if not df_optimal.empty:
                    error_val_opt = (df_optimal['Ideal_Conversion'] - df_optimal['Actual_Conversion']) * 100
                    fig_error.add_trace(go.Scatter(x=df_optimal['step'], y=error_val_opt, mode='lines', name='Optimal Conv. Error', line=dict(color='orange', dash='dot')))
                fig_error.update_layout(title="Concentration Tracking Error", xaxis_title="Steps", yaxis_title="Error (%)", template="plotly_dark")
                st.plotly_chart(fig_error, width='stretch', key=f'err_chart_{iteration}')
                
                st.markdown("### Agent Metrics")
                
                col_m1, col_m2 = st.columns(2)
                
                with col_m1:
                    if not df_current.empty:
                        avg_err_cur = df_current['Conv_Error'].abs().mean() * 100
                        st.metric("Current Avg. Run Error (MAE %)", f"{avg_err_cur:.2f}%")
                    if not df_optimal.empty:
                        avg_err_opt = df_optimal['Conv_Error'].abs().mean() * 100
                        st.metric("Optimal Avg. Run Error (MAE %)", f"{avg_err_opt:.2f}%")
                with col_m2:
                    if not df_current.empty:
                        st.metric("Current Latest Step Error (%)", f"{df_current['Conv_Error'].iloc[-1]*100:.2f}%")
                    if not df_optimal.empty:
                        st.metric("Optimal Latest Step Error (%)", f"{df_optimal['Conv_Error'].iloc[-1]*100:.2f}%")

                
            # Compliance Monitoring (Across Episodes)
            if os.path.exists(metrics_path):
                st.divider()
                st.markdown("## Episode Compliance Monitoring")
                df_metrics = pd.read_csv(metrics_path)
                if not df_metrics.empty:
                    fig_mae = go.Figure()
                    if 'mae' in df_metrics.columns:
                        fig_mae.add_trace(go.Scatter(x=df_metrics['episode'], y=df_metrics['mae']*100, mode='lines', name='MAE (%)', line=dict(color='cyan')))
                    elif 'avg_conv_error' in df_metrics.columns:
                         fig_mae.add_trace(go.Scatter(x=df_metrics['episode'], y=df_metrics['avg_conv_error']*100, mode='lines', name='MAE (%)', line=dict(color='cyan')))
                    
                    fig_mae.update_layout(title="Episode Compliance (MAE %)", xaxis_title="Episode", yaxis_title="Mean Absolute Error (%)", template="plotly_dark")
                    st.plotly_chart(fig_mae, use_container_width=True, key=f'mae_chart_{iteration}')

                    # 2. MSE Plot
                    if 'mse' in df_metrics.columns:
                        fig_mse = go.Figure()
                        fig_mse.add_trace(go.Scatter(x=df_metrics['episode'], y=df_metrics['mse'], mode='lines', name='MSE', line=dict(color='orange')))
                        fig_mse.update_layout(title="Episode Stability (MSE)", xaxis_title="Episode", yaxis_title="Mean Squared Error", template="plotly_dark")
                        st.plotly_chart(fig_mse, use_container_width=True, key=f'mse_chart_{iteration}')
                
    except Exception as e:
        with placeholder.container():
            st.error(f"Error reading data: {e}")
            
    time.sleep(2)
