import numpy as np

# =============================================================================
# Physics Constants — Exactly as in Table 2 of the paper:
# "Development and Validation of Advanced Nonlinear Predictive Control
#  Algorithms for Trajectory Tracking in Batch Polymerization Reactors"
# =============================================================================

# Kinetic parameters
Ad      = 4.4e16                    # s^-1
Ap      = 2.833e9                   # L^0.75 mol^-0.75 s^-1
Ed      = 140.06e3                  # J/mol
Ep      = 7.0711e4                  # J/mol  (paper: 7.0711 x 10^4)
R       = 8.3145                    # J mol^-1 K^-1
epsilon = 0.5                       # exponent on [I]
theta   = 1.25                      # exponent on [M]
deltaHp = -82.2e3                   # J/mol

# Heat transfer
UA      = 27.0283                   # W/°C

# Reactor volume
V       = 0.5                       # L (0.5 L)

# Heater: Paper says Qh_max = 650 W
# The heater is driven by a 4-20 mA signal mapped to 0-650W
Qh_max  = 650.0                     # W

# Stirrer heat: Qs = p0 * rho * n^3 * d^5
p0      = 10.72305
rho_s   = 1000.05                   # kg/m^3
n_rpm   = 200.0 / 60.0              # rps  (200 rpm -> 3.33 rps)
d_imp   = 0.05                      # m (impeller diameter)
Qs      = p0 * rho_s * (n_rpm**3) * (d_imp**5)  # W

# Ambient heat loss: Qloss = alpha*(Tr - Tamb)^beta
# NOTE: paper says Q_loss = alpha*(Tr-Tamb)^beta
# alpha has units W/°C^beta. beta here is the EXPONENT not a separate term.
alpha   = 1.0003                    # W/°C^beta
beta_exp = 0.001845                 # beta exponent (labelled beta in paper)
Tamb    = 27.0                      # °C

# Reactor thermal mass: m_r * c_pr = SUM(m_i * c_pi) for i=1..6
# From Table 2:
#   m1=450g,  cp1=4.184  J/(g°C)   -> solvent/monomer mix
#   m5=220g,  cp5=0.49   J/(g°C)   -> reactor vessel steel
#   m6=7200g, cp6=0.49   J/(g°C)   -> heating/cooling block mass
# (m2=I0=4.5e-5 mol, m3=M0=0.7034 mol are concentration not mass for thermal)
# Paper Eq 32: m_r*c_pr = sum_{i=1}^{6} m_i*c_pi
reactor_thermal_mass = (450 * 4.184) + (220 * 0.49) + (7200 * 0.49)
# = 1882.8 + 107.8 + 3528.0 = 5518.6 J/°C  (paper value)

# Jacket thermal mass: m_j * c_pj
#   m7=18g,   cp7=4.184  J/(g°C)   -> water in jacket
#   m8=240g,  cp8=0.49   J/(g°C)   -> jacket metal mass
mjCpj   = (18 * 4.184) + (240 * 0.49)   # = 75.312 + 117.6 = 192.9 J/°C

# Coolant: Fc in L/min, Cpc = 4.184 J/(g°C)
# Jacket eq: m_j*c_pj * dTj/dt = UA*(Tr-Tj) - Fc*cpc*(Tj-Tc)
# where Fc is in g/min => need to convert L/min to g/s:
#   1 L/min water = 1000 g/min = 16.667 g/s
# So the term becomes: Fc[L/min] * (1000/60)[g/s per L/min] * Cpc[J/(g°C)] * (Tj-Tc)
Cpc     = 4.184                     # J/(g°C) — coolant specific heat
Fc_max  = 0.75                      # L/min
Tc_in   = 20.0                      # °C coolant inlet temperature

# Initial conditions (from paper, but Tj pre-equalized for RL stability)
M0      = 0.7034                    # mol (initial monomer)
I0      = 4.5e-5                    # mol (initial initiator)
Tr0     = 55.0                      # °C (initial reactor temperature)
Tj0     = 55.0                      # °C — pre-equalized (paper: 36.8°C for NMPC experiment,
                                    #       but cold-start causes -492W UA penalty making early
                                    #       RL episodes nearly unrecoverable)


class SurrogateMARLEnv:
    def __init__(self, max_steps=7200, dt=0.5):
        self.max_steps = max_steps
        self.dt = dt
        self.reset()
        
    def reset(self):
        self.current_step = 0
        self.state = {
            'Tr': Tr0,
            'Tj': Tj0,
            'I':  I0,
            'M':  M0
        }
        self.prev_fc = 0.0
        self.prev_heater = 4.0
        return self.state

    def _kinetics_and_energy_ode(self, t, y, fc, heater_ma):
        """
        y = [Tr, Tj, I, M]
        fc        : coolant flow in L/min  (0 to Fc_max=0.75)
        heater_ma : heater signal in mA    (4 to 20)
        """
        Tr, Tj, I_loc, M_loc = y
        
        I_loc = max(I_loc, 1e-9)
        M_loc = max(M_loc, 1e-9)
        Tr_K  = Tr + 273.15

        # ---- Kinetics (Equations 25 & 26 from paper) ----
        Ri = Ad * I_loc * np.exp(-Ed / (R * Tr_K))
        Rp = Ap * (I_loc ** epsilon) * (M_loc ** theta) * np.exp(-Ep / (R * Tr_K))

        # ---- Heat of reaction ----
        # Q_R = d[M]/dt * V * deltaHp  ;  d[M]/dt = -Rp  => Q_R = -(-Rp)*V*deltaHp
        # but deltaHp is negative, so Q_R = Rp * V * (-deltaHp)  [positive for exothermic]
        Qr = -deltaHp * Rp * V        # W (positive when exothermic)

        # ---- Heater power (4–20 mA mapped to 0–Qh_max=650W) ----
        Q_h = ((heater_ma - 4.0) / 16.0) * Qh_max

        # ---- Stirrer dissipation ----
        Q_s = Qs                      # constant (fixed stirrer speed)

        # ---- Ambient heat loss: Q_loss = alpha*(Tr - Tamb)^beta (Eq. 31) ----
        # NOTE: beta_exp is very small (0.001845), so this is nearly linear
        dT_amb = max(Tr - Tamb, 0.0)
        Q_loss = alpha * (dT_amb ** (1.0 + beta_exp))  # W

        # ---- Reactor energy balance (Eq. 27 from paper) ----
        # m_r*c_pr * dTr/dt = Q_R - UA*(Tr - Tj) + Q_h + Q_s - Q_loss
        dTr = (Qr - UA*(Tr - Tj) + Q_h + Q_s - Q_loss) / reactor_thermal_mass

        # ---- Jacket energy balance (Eq. 28 from paper) ----
        # m_j*c_pj * dTj/dt = UA*(Tr - Tj) - Fc*Cpc*(Tj - Tc)
        # Fc in L/min -> g/s = Fc * 1000/60
        fc_gs = fc * (1000.0 / 60.0)          # g/s
        heat_removal = fc_gs * Cpc * (Tj - Tc_in)   # W
        dTj = (UA*(Tr - Tj) - heat_removal) / mjCpj

        return [dTr, dTj, -Ri, -Rp]

    def get_ideal_conversion(self, step):
        t_tot = self.max_steps * self.dt
        k  = 10.0 / t_tot
        x0 = t_tot / 2.0
        conv = 1.0 / (1.0 + np.exp(-k * ((step * self.dt) - x0)))
        return conv

    def step(self, actions):
        """
        actions[0] = heater_norm  (0.0 – 1.0)  -> 4 to 20 mA
        actions[1] = cooler_norm  (0.0 – 1.0)  -> 0 to 0.75 L/min
        """
        raw_h_norm  = float(np.clip(actions[0], 0.0, 1.0))
        raw_fc_norm = float(np.clip(actions[1], 0.0, 1.0))

        raw_h  = 4.0  + raw_h_norm  * 16.0       # mA  (4–20)
        raw_fc = raw_fc_norm * Fc_max              # L/min (0–0.75)

        # ---- Physics Shield ----
        y_curr = [self.state['Tr'], self.state['Tj'], self.state['I'], self.state['M']]
        max_dTr = (75.0 - self.state['Tr']) / self.dt
        min_dTr = (40.0 - self.state['Tr']) / self.dt

        hyp = self._kinetics_and_energy_ode(0, y_curr, raw_fc, raw_h)
        fc  = raw_fc
        h   = raw_h
        action_modified = False

        if hyp[0] > max_dTr:
            h = 4.0
            hyp2 = self._kinetics_and_energy_ode(0, y_curr, fc, h)
            if hyp2[0] > max_dTr:
                fc = Fc_max
            action_modified = True
        elif hyp[0] < min_dTr:
            fc = 0.0
            hyp2 = self._kinetics_and_energy_ode(0, y_curr, fc, h)
            if hyp2[0] < min_dTr:
                h = 20.0
            action_modified = True

        # ---- Integrate (Forward Euler, sub-steps for stability) ----
        y0 = [self.state['Tr'], self.state['Tj'], self.state['I'], self.state['M']]
        sub_steps = max(1, int(self.dt / 0.1))
        dt_sim    = self.dt / sub_steps
        for _ in range(sub_steps):
            d = self._kinetics_and_energy_ode(0, y0, fc, h)
            y0[0] += d[0] * dt_sim
            y0[1] += d[1] * dt_sim
            y0[2] += d[2] * dt_sim
            y0[3] += d[3] * dt_sim
            # Hard clamp to prevent blow-up
            y0[0] = float(np.clip(y0[0], 30.0, 80.0))
            y0[1] = float(np.clip(y0[1], 15.0, 80.0))
            y0[2] = max(y0[2], 1e-12)
            y0[3] = max(y0[3], 1e-12)

        next_Tr = float(y0[0])
        next_Tj = float(y0[1])
        next_I  = float(y0[2])
        next_M  = float(y0[3])

        conv_after = (M0 - next_M) / M0
        ideal_conv = float(self.get_ideal_conversion(self.current_step))

        # ================================================================
        # INDEPENDENT REWARD CALCULATION FOR MATD3
        # ================================================================

        # 1. Heater Agent Reward (π_H)
        conv_err = abs(ideal_conv - conv_after)
        early_mult = 2.0 if self.current_step < 2000 else 1.0
        reward_h = -conv_err * 200.0 * early_mult

        if conv_after > ideal_conv + 0.02:
            reward_h -= 1000.0 * (conv_after - ideal_conv)  # overshoot

        # Action-guidance: reward heater for applying power when behind
        if conv_after < ideal_conv - 0.01:
            reward_h += raw_h_norm * 50.0
        elif conv_after > ideal_conv + 0.01:
            reward_h -= raw_h_norm * 50.0

        # Basal warmth incentive
        if next_Tr < 55.0:
            reward_h += (next_Tr - 35.0) * 0.5

        # 2. Cooler Agent Reward (π_C)
        reward_c = 0.0
        if next_Tr > 60.0:
            reward_c -= (next_Tr - 60.0) * 10.0
            reward_c += raw_fc_norm * 50.0      # reward cooling when hot
        elif next_Tr < 50.0:
            reward_c -= (50.0 - next_Tr) * 10.0
            reward_c -= raw_fc_norm * 400.0     # big penalty for cooling when cold

        dc_fc = abs(fc - self.prev_fc) / Fc_max
        reward_c -= dc_fc * 5.0

        if raw_fc_norm < 0.02 or raw_fc_norm > 0.97:
            reward_c -= 2.0

        # Safety check — hard terminate only for RUNAWAY (Tr > 75°C)
        # Low Tr < 40°C gets a massive penalty but does NOT terminate the episode.
        # This ensures MAE is always computed over the full MAX_STEPS horizon.
        done = False
        termination_reason = ""
        if next_Tr > 75.0:
            done = True
            termination_reason = f"Thermal RUNAWAY: {next_Tr:.2f}C"
            reward_c -= 5000.0
            reward_h -= 5000.0
        elif next_Tr < 40.0:
            # Big penalty but keep going — agents must learn to recover
            reward_c -= (40.0 - next_Tr) * 500.0
            reward_h -= (40.0 - next_Tr) * 500.0

        self.current_step += 1
        if self.current_step >= self.max_steps:
            done = True
            termination_reason = "Max steps reached"

        self.state = {'Tr': next_Tr, 'Tj': next_Tj, 'I': next_I, 'M': next_M}
        self.prev_fc     = fc
        self.prev_heater = h

        info = {
            'termination_reason':  termination_reason,
            'ideal_conversion':    ideal_conv,
            'actual_conversion':   conv_after,
            'Fc':                  fc,
            'H':                   h,
            'raw_Fc':              raw_fc,
            'raw_H':               raw_h,
            'shield_activated':    action_modified
        }

        return self.state, (reward_h, reward_c), done, info
