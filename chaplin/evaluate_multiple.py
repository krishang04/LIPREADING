import torch
import pandas as pd
from difflib import SequenceMatcher
from pipelines.pipeline import InferencePipeline

# --- Configuration ---
config_file = "./configs/LRS3_V_WER19.1.ini"
csv_file = "evaluation.csv"

# --- Load model once ---
print("Loading model...")
model = InferencePipeline(
    config_file,
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
    detector="mediapipe",
    face_track=True
)

# --- Accuracy helper ---
def similarity(a, b):
    return SequenceMatcher(None, a.lower(), b.lower()).ratio() * 100

# --- Read CSV ---
data = pd.read_csv(csv_file)

results = []

print("\n=== Batch Evaluation ===")
for i, row in data.iterrows():
    video_path = row["video_path"]
    expected = row["expected_text"]

    print(f"\n🎥 Processing clip {i+1}/{len(data)}: {video_path}")
    predicted = model(video_path)

    acc = similarity(predicted, expected)
    print(f"Expected : {expected}")
    print(f"Predicted: {predicted}")
    print(f"✅ Accuracy: {acc:.2f}%")

    results.append({"video_path": video_path, "expected": expected, "predicted": predicted, "accuracy": acc})

# --- Save all results ---
df = pd.DataFrame(results)
df.to_csv("evaluation_results.csv", index=False)
mean_acc = df["accuracy"].mean()

print("\n===========================")
print(f"🎯 Average Accuracy: {mean_acc:.2f}%")
print("📁 Results saved to evaluation_results.csv")
