import serial, time, os
port = os.getenv("ESP32_COM_PORT", "COM7")
print(f"🔍 Trying {port}")
try:
    ser = serial.Serial(port, 9600, timeout=2)
    time.sleep(2)
    ser.write(b"Hello from Python!\n")
    print("✅ Message sent — check LCD")
    ser.close()
except Exception as e:
    print("❌ Serial error:", e)
