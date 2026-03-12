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

    def step(self, action_t_ref, action_fc_h):
        """
        action_t_ref: The setpoint temperature chosen by the Conversion Agent (e.g. 20 to 90)
        action_fc_h: Dict {'Fc': float [0.05, 0.75], 'H': float [4.0, 20.0]} chosen by Tracker Agent
        """
        t_ref = action_t_ref
        fc = action_fc_h.get('Fc', 0.05)
        h = action_fc_h.get('H', 4.0)
        
        # Base conversion before step
        conv_before = (M0 - self.state['M']) / M0
        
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
        
        conv_after = (M0 - next_M) / M0
        
        # Tracker Reward: Give heavy penalties for being far off to force action
        tracker_err = abs(next_Tr - t_ref)
        # Cap squared error to prevent NaN explosion
        tracker_reward = - min((tracker_err**2), 10000.0) - 10.0 * tracker_err - 0.5 * abs(next_Tr - self.state['Tr'])
        
        # Conversion Reward: Promote following the ideal conversion profile
        # First Priority: Concentration Tracking
        ideal_conv = self.get_ideal_conversion(self.current_step)
        conv_err = abs(ideal_conv - conv_after)
        
        # Stability Term: If tracking is high (error is low), reward similarity to previous action
        # Stability Term: Always penalize erratic setpoint jumping to stop the SAC agent from "hunting"
        stability_reward = -abs(t_ref - self.prev_t_ref) * 10.0
        
        # Heavy Penalty for Overshooting Conversion (Burning initiator too early)
        # We give a 2% buffer, then penalize scaling proportionally to the overshoot magnitude
        overshoot_penalty = 0.0
        if conv_after > ideal_conv + 0.02:
            overshoot_penalty = -1000.0 * (conv_after - ideal_conv)
        
        # Early Error Penalty: Heavier penalty for deviations early on to save initiator and prevent early overheating
        if self.current_step < 2000:
            early_penalty_multiplier = 2.0
        else:
            early_penalty_multiplier = 1.0

        conversion_reward = (-conv_err * 200.0 * early_penalty_multiplier) + stability_reward + overshoot_penalty
        # Safety Check
        done = False
        termination_reason = ""
        if next_Tr > self.safety_limit:
            # conversion_reward -= 500 # Heavy penalty for boiling - already covered or keep for learning
            # tracker_reward -= 500
            pass 
            
        self.current_step += 1
        if self.current_step >= self.max_steps:
            done = True
            termination_reason = "Max steps reached"
            
        self.state = {'Tr': next_Tr, 'Tj': next_Tj, 'I': next_I, 'M': next_M}
        self.prev_fc = fc
        self.prev_heater = h
        self.prev_t_ref = t_ref
        
        rewards = {
            'tracker': tracker_reward,
            'conversion': conversion_reward
        }
        
        info = {
            'termination_reason': termination_reason,
            'ideal_conversion': ideal_conv,
            'actual_conversion': conv_after,
            'T_ref': t_ref,
            'Fc': fc,
            'H': h
        }
        
        return self.state, rewards, done, info
