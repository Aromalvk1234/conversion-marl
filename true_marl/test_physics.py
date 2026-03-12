import sys
sys.path.insert(0, r'c:\Users\MAHE.MIT-ICE-LAB7-10\Documents\conversion_marl\true_marl')
from surrogate_env_marl import (reactor_thermal_mass, mjCpj, UA, Qh_max,
                                 Qs, Tamb, alpha, beta_exp, Cpc, Tr0, Tj0)

print("=== Heat Balance Analysis at Initial Conditions ===")
print(f"Tr0={Tr0}°C, Tj0={Tj0}°C")
print(f"Qh_max={Qh_max}W, reactor_thermal_mass={reactor_thermal_mass:.1f} J/K")
print()

# Scenario 1: Heater FULL, Cooler OFF
Tr, Tj, fc, h_ma = Tr0, Tj0, 0.0, 20.0
Q_h = ((h_ma - 4.0) / 16.0) * Qh_max
UA_term = UA * (Tj - Tr)
dT_amb = max(Tr - Tamb, 0.0)
Q_loss = alpha * (dT_amb ** (1.0 + beta_exp))
fc_gs = fc * (1000.0 / 60.0)
Q_removal = fc_gs * Cpc * (Tj - 20.0)
net_q = UA_term + Q_h + Qs - Q_loss
dTr = net_q / reactor_thermal_mass
dTj = (UA * (Tr - Tj) - Q_removal) / mjCpj
print(f"Heater FULL, Cooler OFF:")
print(f"  UA*(Tj-Tr) = {UA_term:.1f} W  (jacket dragging reactor!)")
print(f"  Q_h        = {Q_h:.1f} W")
print(f"  Q_loss     = {Q_loss:.1f} W")
print(f"  Net Q_r    = {net_q:.1f} W")
print(f"  dTr/step   = {dTr:.4f} °C/step  -> to hit 65C needs {int((65-Tr)/dTr)} steps")
print(f"  dTj/step   = {dTj:.4f} °C/step")
print()

# Scenario 2: Heater ZERO, Cooler MED
h_ma, fc = 4.0, 0.375
Q_h = 0.0
fc_gs = fc * (1000.0 / 60.0)
UA_term = UA * (Tj - Tr)   # still -491W!
Q_removal = fc_gs * Cpc * (Tj - 20.0)
dTj = (UA * (Tr - Tj) - Q_removal) / mjCpj
net_q = UA_term + Q_h + Qs - Q_loss
dTr = net_q / reactor_thermal_mass
print(f"Heater ZERO, Cooler 50%:")
print(f"  UA*(Tj-Tr) = {UA_term:.1f} W  <- dominates!")
print(f"  Net Q_r    = {net_q:.1f} W")
print(f"  dTr/step   = {dTr:.4f} °C/step  -> hits 40C in {int((Tr-40)/abs(dTr))} steps if negative!")
print(f"  dTj/step   = {dTj:.4f} °C/step")
print()

# Key problem: Tj starts at 36.8°C, much colder than Tr=55°C
# UA*(Tj-Tr) = 27.03*(36.8-55) = -491.9W  ALWAYS pulling Tr DOWN at start
print(f"ROOT CAUSE: UA*(Tj0-Tr0) = {UA*(Tj0-Tr0):.1f} W  (jacket sinks {abs(UA*(Tj0-Tr0)):.0f}W from reactor at t=0!)")
print(f"Heater max output = {Qh_max}W  -> net margin at start = {Qh_max + UA*(Tj0-Tr0):.1f}W only")
print()
print(f"TIME to warm Tj from {Tj0} to {Tr0} (with cooler OFF):")
# rough estimate
dTj_warmup = UA*(Tr0-Tj0) / mjCpj
print(f"  dTj/step at start = {dTj_warmup:.3f} °C/step -> ~{int((Tr0-Tj0)/dTj_warmup)} steps to equalize")
