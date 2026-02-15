import os, time, serial

port = os.getenv("ESP32_COM_PORT", "COM5")  # change if your port is different
print(f"Opening {port} @115200...")
ser = serial.Serial(port, 115200, timeout=1)
time.sleep(2)  # small warm-up for the USB-serial

messages = [
    "Hello from PC!",
    "This is MuteMate 🚀",
    "If you see this on LCD, serial works.",
]
for m in messages:
    ser.write((m + "\n").encode("utf-8"))
    print("Sent:", m)
    time.sleep(2)

ser.close()
print("Done.")
