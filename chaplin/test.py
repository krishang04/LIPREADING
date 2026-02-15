import time
import serial
import os

# get COM port from environment variable
com_port = os.getenv("ESP32_COM_PORT", "COM5")  # fallback to COM5

try:
    ser = serial.Serial(com_port, 115200, timeout=1)
    print(f"✅ Connected to ESP32 on {com_port}")
except Exception as e:
    print(f"❌ [LCD serial error] Could not connect: {e}")
    exit(1)

while True:
    if ser.in_waiting:
        line = ser.readline().decode("utf-8", errors="ignore").strip()
        print(f"[ESP32] {line}")
    time.sleep(0.1)
