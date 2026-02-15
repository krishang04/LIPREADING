import os
import time
import cv2
import torch
import hydra
import keyboard
import serial
import serial.tools.list_ports
from concurrent.futures import ThreadPoolExecutor
from pipelines.pipeline import InferencePipeline
from ollama import chat
from pydantic import BaseModel
import numpy as np
from difflib import SequenceMatcher


# ------------------- Pydantic Model -------------------
class ChaplinOutput(BaseModel):
    list_of_changes: str
    corrected_text: str


# ------------------- Utility: Text Confidence Proxy -------------------
def text_confidence(text):
    """
    Rough heuristic confidence metric (0–1):
    - Penalizes random characters, very short/long words, and noise.
    - High score means text looks linguistically clean.
    """
    if not text.strip():
        return 0.0
    clean_text = ''.join(c for c in text if c.isalnum() or c.isspace())
    words = clean_text.split()
    avg_len = np.mean([len(w) for w in words]) if words else 0
    alpha_ratio = sum(c.isalpha() for c in text) / max(1, len(text))
    base = min(1.0, (alpha_ratio * 0.7) + (0.3 if 3 <= avg_len <= 8 else 0))
    return round(base, 2)


# ------------------- Main Class -------------------
class Chaplin:
    def __init__(self):
        self.vsr_model = None
        self.recording = False
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.output_prefix = "data\\clips\\clip_"
        self.res_factor = 3
        self.fps = 16
        self.frame_interval = 1 / self.fps
        self.frame_compression = 25

        os.makedirs("data\\clips", exist_ok=True)
        self.ser = self._connect_esp32_serial()

    # ---------------- Serial Setup ----------------
    def _connect_esp32_serial(self):
        candidates = []
        port_from_env = os.getenv("ESP32_COM_PORT")
        if port_from_env:
            candidates.append(port_from_env)
        for p in serial.tools.list_ports.comports():
            desc = (p.description or "").lower()
            if any(k in desc for k in ["ch340", "cp210", "usb-serial", "silicon labs", "esp32"]):
                candidates.append(p.device)
        candidates += [f"COM{i}" for i in range(3, 12)]

        print(f"🔍 Searching possible ports: {candidates}")
        for dev in candidates:
            try:
                ser = serial.Serial(dev, 9600, timeout=2)
                time.sleep(2)
                print(f"✅ ESP32 LCD connected on {dev}")
                self._send_to_lcd(ser, "MuteMate Ready")
                return ser
            except Exception as e:
                print(f"⏳ Tried {dev} -> {e}")
        print("⚠️ ESP32 LCD not found.")
        return None

    # ---------------- LCD Output ----------------
    def _sanitize_for_lcd(self, text: str) -> str:
        return (text or "").replace("\r", " ").replace("\n", " ").strip()[:120]

    def _send_to_lcd(self, ser, text: str):
        if not ser:
            return
        try:
            ser.write((self._sanitize_for_lcd(text) + "\n").encode("utf-8"))
        except Exception as e:
            print(f"[LCD serial error] {e}")

    # ---------------- Inference ----------------
    def perform_inference(self, video_path):
        """Run lipreading + correction + confidence evaluation."""
        # Step 1: lipreading
        raw_output = self.vsr_model(video_path)
        corrected_text = raw_output
        try:
            response = chat(
                model="llama3.2",
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are an assistant that corrects lipreading outputs. "
                            "Fix small errors and punctuation. Respond in JSON with 'list_of_changes' and 'corrected_text'."
                        ),
                    },
                    {"role": "user", "content": f"Transcription:\n\n{raw_output}"},
                ],
                format=ChaplinOutput.model_json_schema(),
            )
            chat_output = ChaplinOutput.model_validate_json(response.message.content)
            corrected_text = chat_output.corrected_text or raw_output
        except Exception as e:
            print("[LLM correction skipped]", e)

        if corrected_text and corrected_text[-1] not in [".", "?", "!"]:
            corrected_text += "."

        # Step 2: Confidence + Readability metrics
        confidence = text_confidence(corrected_text)
        clarity = SequenceMatcher(None, raw_output.lower(), corrected_text.lower()).ratio()
        overall_score = round((confidence + clarity) / 2, 2)

        # Step 3: Output results
        print("\n───────────────────────────────")
        print(f"[RAW] {raw_output}")
        print(f"[CORRECTED] {corrected_text}")
        print(f"🤖 Model Confidence: {confidence:.2f}")
        print(f"🧠 Clarity (LLM match): {clarity:.2f}")
        print(f"📊 Combined Accuracy Score: {overall_score:.2f}")
        print("───────────────────────────────\n")

        # Step 4: Show text on LCD
        lcd_text = f"{corrected_text[:16]}"
        self._send_to_lcd(self.ser, lcd_text)
        return corrected_text

    # ---------------- Webcam Recorder ----------------
    def start_webcam(self):
        cap = cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640 // self.res_factor)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480 // self.res_factor)
        frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        last_frame_time = time.time()
        out, frame_count = None, 0
        futures = []

        while True:
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                print("🛑 Exiting...")
                break

            ret, frame = cap.read()
            if not ret:
                continue

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            normalized = cv2.equalizeHist(gray)
            current_time = time.time()

            if current_time - last_frame_time >= self.frame_interval:
                status = "Recording..." if self.recording else "Idle"
                cv2.putText(normalized, status, (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

                if self.recording:
                    if out is None:
                        output_path = f"data\\clips\\clip_{time.time_ns() // 1_000_000}.mp4"
                        out = cv2.VideoWriter(output_path,
                                              cv2.VideoWriter_fourcc(*"mp4v"),
                                              self.fps, (frame_width, frame_height), False)
                    out.write(normalized)
                    frame_count += 1
                elif not self.recording and frame_count > 0:
                    if out is not None:
                        out.release()
                        futures.append(self.executor.submit(self.perform_inference, output_path))
                    out, frame_count = None, 0

                cv2.imshow("MuteMate", cv2.flip(normalized, 1))
                last_frame_time = current_time

            for fut in list(futures):
                if fut.done():
                    futures.remove(fut)

        cap.release()
        cv2.destroyAllWindows()

    # ---------------- Key Bindings ----------------
    def on_action(self, event):
        if event.event_type == keyboard.KEY_DOWN and event.name == "alt":
            self.recording = not self.recording
            print(f"🎙️ {'Recording started' if self.recording else 'Stopped recording'}")
            self._send_to_lcd(self.ser, "Recording..." if self.recording else "Idle")


# ------------------- Hydra Entry -------------------
@hydra.main(version_base=None, config_path="hydra_configs", config_name="default")
def main(cfg):
    chaplin = Chaplin()
    keyboard.hook(lambda e: chaplin.on_action(e))
    chaplin.vsr_model = InferencePipeline(
        cfg.config_filename,
        device=torch.device(
            f"cuda:{cfg.gpu_idx}" if torch.cuda.is_available() and cfg.gpu_idx >= 0 else "cpu"
        ),
        detector=cfg.detector,
        face_track=True,
    )
    print("✅ Model loaded! ALT = record/stop, Q = quit.")
    chaplin.start_webcam()


if __name__ == "__main__":
    main()
