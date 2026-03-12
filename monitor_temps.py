import time
import platform
import psutil

def get_cpu_temperature():
    """
    Attempts to get the CPU temperature.
    Note: On Windows, getting CPU temperature natively in Python can be tricky
    and often requires third-party tools like OpenHardwareMonitor to be running,
    or using WMI (which may require Administrator privileges).
    """
    system = platform.system()
    
    if system == "Windows":
        try:
            import wmi
            w = wmi.WMI(namespace="root\\wmi")
            temperatures = w.MSAcpi_ThermalZoneTemperature()
            for temp in temperatures:
                # WMI returns temperature in tenths of degrees Kelvin
                celsius = (temp.CurrentTemperature / 10.0) - 273.15
                return celsius
        except ImportError:
            return "Unavailable (Please install 'wmi' package: pip install WMI)"
        except Exception:
            # WMI ThermalZoneTemperature is often blocked by manufacturer drivers
            # or requires Admin privileges.
            return "Unavailable (Requires Admin privileges or unsupported by motherboard)"
            
    elif system == "Linux":
        try:
            temps = psutil.sensors_temperatures()
            if not temps:
                return "Unavailable"
            for name, entries in temps.items():
                if name.startswith('coretemp'):
                    return entries[0].current
            return list(temps.values())[0][0].current
        except Exception:
            return "Unavailable"
            
    return "Unsupported OS"

def monitor_cpu(interval=1.0):
    print(f"Monitoring CPU Stats (Press Ctrl+C to stop)...")
    print("-" * 55)
    try:
        while True:
            # Get CPU usage
            cpu_usage = psutil.cpu_percent(interval=interval)
            
            # Get CPU frequency
            cpu_freq = psutil.cpu_freq()
            freq_str = f"{cpu_freq.current:.0f} MHz" if cpu_freq else "N/A"
            
            # Get CPU temperature
            temp = get_cpu_temperature()
            temp_str = f"{temp:.1f} °C" if isinstance(temp, float) else temp
            
            print(f"CPU Load: {cpu_usage:5.1f}% | Freq: {freq_str:>8} | Temp: {temp_str}")
            
    except KeyboardInterrupt:
        print("\nMonitoring stopped.")

if __name__ == "__main__":
    monitor_cpu()
