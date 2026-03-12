import numpy as np
from scipy.integrate import solve_ivp
import time

# Physics Constants (from original spec and extracted eqns)
Ad      = 4.4e16
Ed      = 140.06e3
Ap      = 1.7e11 / 60
Ep      = 16.9e3 / 0.239
deltaHp = -82.2e3
UA      = 27.0283 
Qs      = 0.1237 # approx 12.41e-2 from stirrer Np*n^3*d^5*rho
V       = 0.5
Tamb    = 27
Cpc     = 4.184
R       = 8.3145
alpha   = 1.0003
beta1   = 0.001845
epsilon = 0.5
theta   = 1.25   # Updated to 1.25 as per new 2021 model limits
m1      = 450
cp1     = 4.184
reactor_thermal_mass = (450 * 4.184) + (220 * 0.49) + (7200 * 0.49) # Solv + Stirrer + Vessel
mjCpj   = (18*4.184)+(240*0.49) # 192.9
M0      = 0.7034
I0      = 4.5e-5 # Crucial fix: was 4.5e-3 (100x too large) causing massive initiator burn

class SurrogateConversionEnv:
    def __init__(self, max_steps=7200, safety_limit=75.0, dt=0.5):
        self.max_steps = max_steps
        self.safety_limit = safety_limit
        self.dt = dt
        self.reset()
        
    def reset(self):
        self.current_step = 0
        # State: [Tr, Tj, I, M]
        self.state = {
            'Tr': 45.0, 
            'Tj': 45.0, 
            'I': I0, 
            'M': M0
        }
        self.prev_fc = 0.0
        self.prev_heater = 4.0
        self.prev_t_ref = 45.0
        return self.state

    def _kinetics_and_energy_ode(self, t, y, fc, heater_ma):
        Tr, Tj, I_loc, M_loc = y
        
        # Ensure non-negative concentrations and valid temperatures
        I_loc = max(I_loc, 1e-9)
        M_loc = max(M_loc, 1e-9)
        Tr_K = Tr + 273.15
        
        # Kinetics (Eq 25-26) with corrected scaling
        # In batch reactors, decomposition and propagation can be very slow or fast depending on constants.
        # Adding a scaling factor to make the conversion non-linear within the 7200s window
        # Kinetics (Eq 12, 13) 
        Ri = Ad * I_loc * np.exp(-Ed / (R * Tr_K))
        Rp = Ap * (I_loc ** epsilon) * (M_loc ** theta) * np.exp(-Ep / (R * Tr_K))
        
        # Heat generation (Eq 16)
        Qr = -deltaHp * Rp * V  
        
        # Heater (Q_h): Mapping mA to Watts. Paper lists 1500W max heater.
        Q_h = ((heater_ma - 4.0) / 16.0) * 1500.0
        
        # Heat loss to ambient (Eq 18 equivalent)
        heat_loss = alpha * (Tr - Tamb) + beta1 * (Tr - Tamb)**2
        
        # Reactor energy balance (Eq 14)
        # m_r * cp_r * dTr/dt = Qr + UA(Tj - Tr) + Q_h + Q_s - Q_loss
        dTr = (Qr + UA*(Tj - Tr) + Q_h + Qs - heat_loss) / reactor_thermal_mass
        
        # Jacket energy balance (Eq 15)
        # Fc removes heat (Tc = 20C). The paper uses Fc * rho * Cpc * (Tc - Tj).
        T_coolant_in = 20.0
        fc_norm = fc / 0.75 # normalize based on 0.75 max
        heat_removal = fc_norm * 250.0 * (Tj - T_coolant_in) # Fc * rho_c * Cpc
        
        dTj = (UA*(Tr - Tj) - heat_removal) / mjCpj
        
        return [dTr, dTj, -Ri, -Rp]

    def get_ideal_conversion(self, step):
        # A hypothetical ideal conversion trajectory over 7200s
        # S-curve reaching ~95% conversion by 7200s
        t_tot = self.max_steps * self.dt
        # Sigmoid shape
        k = 10 / t_tot
        x0 = t_tot / 2
        conv = 1.0 / (1.0 + np.exp(-k * ((step * self.dt) - x0)))
        return conv

    def step(self, action_fc_h):
        """
        action_fc_h: Dict {'Fc': float [0.0, 0.75], 'H': float [4.0, 20.0]} chosen by the single Agent
        """
        raw_fc = action_fc_h.get('Fc', 0.05)
        raw_h = action_fc_h.get('H', 4.0)
        
        # --- PHYSICS SHIELD (Safe RL Action Projection) ---
        # Calculate the base thermal derivatives without actuators
        y_curr = [self.state['Tr'], self.state['Tj'], self.state['I'], self.state['M']]
        
        # We need to ensure that dTr over this dt does NOT push Tr outside [40, 75]
        max_dTr = (75.0 - self.state['Tr']) / self.dt
        min_dTr = (40.0 - self.state['Tr']) / self.dt
        
        # Pre-calculate the impending derivative with raw actions
        hyp_d_vars = self._kinetics_and_energy_ode(0, y_curr, raw_fc, raw_h)
        impending_dTr = hyp_d_vars[0]
        
        # Force the actions into safe bounds
        fc = raw_fc
        h = raw_h
        
        if impending_dTr > max_dTr:
            # Danger: Overheating. Kill heater to minimum, and crank coolant if necessary.
            h = 4.0 
            # Re-check derivative with H off. If still too hot, we max out coolant.
            hyp_d_vars_safe = self._kinetics_and_energy_ode(0, y_curr, fc, h)
            if hyp_d_vars_safe[0] > max_dTr:
                fc = 0.75 # Max coolant
                
        elif impending_dTr < min_dTr:
            # Danger: Overcooling. Kill coolant, and crank heater if necessary.
            fc = 0.0
            # Re-check derivative with Fc off. If still too cold, we max out heater.
            hyp_d_vars_safe = self._kinetics_and_energy_ode(0, y_curr, fc, h)
            if hyp_d_vars_safe[0] < min_dTr:
                h = 20.0 # Max heater
        # ----------------------------------------------------
        
        # Base conversion before step
        conv_before = (self.M0 - self.state['M']) / self.M0 if hasattr(self, 'M0') else (0.7034 - self.state['M']) / 0.7034
        
        # Integrate ODE using Fast Forward Euler with stable micro-steps
        y0 = [self.state['Tr'], self.state['Tj'], self.state['I'], self.state['M']]
        sub_steps = max(1, int(self.dt / 0.5))
        dt_sim = self.dt / sub_steps
        for _ in range(sub_steps):
            d_vars = self._kinetics_and_energy_ode(0, y0, fc, h)
            y0[0] += d_vars[0] * dt_sim
            y0[1] += d_vars[1] * dt_sim
            y0[2] += d_vars[2] * dt_sim
            y0[3] += d_vars[3] * dt_sim
            
        next_Tr, next_Tj, next_I, next_M = y0
        
        M0_val = self.M0 if hasattr(self, 'M0') else 0.7034
        conv_after = (M0_val - next_M) / M0_val
                
        # Conversion Reward: Promote following the ideal conversion profile
        # First Priority: Concentration Tracking
        ideal_conv = self.get_ideal_conversion(self.current_step)
        conv_err = abs(ideal_conv - conv_after)
        
        # Stability Term: Always penalize erratic actuator jumping to stop the agent from "hunting"
        # Scaling Fc (0 to 0.75) and H (4 to 20) roughly to parity for the penalty.
        dc_fc = abs(fc - self.prev_fc) / 0.75
        dc_h = abs(h - self.prev_heater) / 16.0
        stability_reward = -(dc_fc + dc_h) * 10.0
        
        # Anti-Flatline Penalty: Discourage getting stuck at pure 0.0 or 1.0 boundary actions
        if (fc < 0.02 or fc > 0.73) or (h < 4.2 or h > 19.8):
            stability_reward -= 50.0
        
        # Heavy Penalty for Overshooting Conversion (Burning initiator too early)
        overshoot_penalty = 0.0
        if conv_after > ideal_conv + 0.02:
            overshoot_penalty = -1000.0 * (conv_after - ideal_conv)
        
        # Early Error Penalty: Heavier penalty for deviations early on to save initiator and prevent early overheating
        if self.current_step < 2000:
            early_penalty_multiplier = 2.0
        else:
            early_penalty_multiplier = 1.0

        # Temperature Constraint Penalty: Temps must be strictly between 40 and 75 deg
        temperature_penalty = 0.0
        if next_Tr < 40.0 or next_Tr > 75.0:
            temperature_penalty = -5000.0

        conversion_reward = (-conv_err * 200.0 * early_penalty_multiplier) + stability_reward + overshoot_penalty + temperature_penalty
        
        # Safety Check
        done = False
        termination_reason = ""
        if next_Tr > 75.0 or next_Tr < 40.0:
            done = True
            termination_reason = f"Temperature constraint violated: {next_Tr:.2f}C"
            
        self.current_step += 1
        if self.current_step >= self.max_steps:
            done = True
            termination_reason = "Max steps reached"
            
        self.state = {'Tr': next_Tr, 'Tj': next_Tj, 'I': next_I, 'M': next_M}
        self.prev_fc = fc
        self.prev_heater = h
        # self.prev_t_ref = t_ref (Removed for direct control)
        
        rewards = {
            'tracker': 0.0, # Tracker replaced by direct control
            'conversion': conversion_reward
        }
        
        info = {
            'termination_reason': termination_reason,
            'ideal_conversion': ideal_conv,
            'actual_conversion': conv_after,
            'Fc': fc,            # The ACTUAL SAFE action taken
            'H': h,
            'raw_Fc': raw_fc,    # The raw UN-SAFE action requested by the neural network
            'raw_H': raw_h
        }
        
        return self.state, rewards, done, info
