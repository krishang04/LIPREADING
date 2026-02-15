import os
import torch
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from pipelines.pipeline import InferencePipeline
import torch.nn as nn
import torch.optim as optim
import cv2
import numpy as np

# ---------------------- CONFIG ----------------------
CSV_PATH = "data\\clips\\training_data.csv"
CONFIG_FILE = "./configs/LRS3_V_WER19.1.ini"
SAVE_PATH = "vsr_model_finetuned.pt"
EPOCHS = 3
BATCH_SIZE = 1
LR = 1e-4

# ---------------------- DATASET ----------------------
class LipDataset(Dataset):
    def __init__(self, csv_file):
        self.data = pd.read_csv(csv_file)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        video_path = row["video_path"]
        label = row["expected_text"]

        # load frames
        cap = cv2.VideoCapture(video_path)
        frames = []
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            frames.append(cv2.resize(gray, (96, 96)))
        cap.release()

        frames = np.stack(frames, axis=0)
        frames = torch.tensor(frames, dtype=torch.float32).unsqueeze(1) / 255.0
        return frames, label

# ---------------------- TRAINER ----------------------
class FineTuner:
    def __init__(self):
        print("🚀 Loading base lipreading model...")
        self.model = InferencePipeline(CONFIG_FILE, device=torch.device("cuda" if torch.cuda.is_available() else "cpu"))
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.optimizer = optim.Adam(self.model.parameters(), lr=LR)
        self.criterion = nn.CTCLoss()

    def encode_text(self, text):
        alphabet = list("abcdefghijklmnopqrstuvwxyz '")
        mapping = {c: i + 1 for i, c in enumerate(alphabet)}
        mapping["<blank>"] = 0
        encoded = [mapping.get(c, 0) for c in text.lower()]
        return torch.tensor(encoded, dtype=torch.long)

    def train(self, dataloader):
        print("🧠 Starting fine-tuning...")
        self.model.train()
        for epoch in range(EPOCHS):
            total_loss = 0
            for frames, label in dataloader:
                frames = frames.to(self.device)
                encoded = self.encode_text(label[0]).unsqueeze(0)
                self.optimizer.zero_grad()

                output = self.model.forward(frames)
                output = output.permute(1, 0, 2)  # time × batch × classes

                input_lengths = torch.full((1,), output.size(0), dtype=torch.long)
                target_lengths = torch.full((1,), encoded.size(1), dtype=torch.long)

                loss = self.criterion(output.log_softmax(2), encoded, input_lengths, target_lengths)
                loss.backward()
                self.optimizer.step()
                total_loss += loss.item()

            print(f"✅ Epoch [{epoch+1}/{EPOCHS}] | Loss: {total_loss/len(dataloader):.4f}")

        torch.save(self.model.state_dict(), SAVE_PATH)
        print(f"💾 Fine-tuned model saved as {SAVE_PATH}")

# ---------------------- MAIN ----------------------
def main():
    dataset = LipDataset(CSV_PATH)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
    tuner = FineTuner()
    tuner.train(dataloader)

if __name__ == "__main__":
    main()
