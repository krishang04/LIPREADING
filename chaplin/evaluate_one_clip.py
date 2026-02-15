import torch
from pipelines.pipeline import InferencePipeline
from difflib import SequenceMatcher

# --- Configuration ---
video_path = r"C:\Users\Krishang Ashwini\Desktop\LIPREADING\chaplin\data\clips\hellohowareyou.mp4"
expected_text = "hello how are you"
config_file = "./configs/LRS3_V_WER19.1.ini"

# --- Load model ---
print("Loading model...")
model = InferencePipeline(
    config_file,
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
    detector="mediapipe",
    face_track=True
)

# --- Run inference ---
print(f"🎥 Processing: {video_path}")
predicted_text = model(video_path)

# --- Compare expected vs predicted ---
def similarity(a, b):
    """Calculate string similarity ratio (0–100%)."""
    return SequenceMatcher(None, a.lower(), b.lower()).ratio() * 100

accuracy = similarity(predicted_text, expected_text)

# --- Display results ---
print("\n=== Single Clip Evaluation ===")
print(f"🎯 Expected : {expected_text}")
print(f"🗣️ Predicted: {predicted_text}")
print(f"✅ Accuracy : {accuracy:.2f}%")

# --- Optional: save to log file ---
with open("single_test_log.txt", "a", encoding="utf-8") as f:
    f.write(f"{video_path}, Expected: {expected_text}, Predicted: {predicted_text}, Accuracy: {accuracy:.2f}%\n")
