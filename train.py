import pandas as pd
import torch
from torch.utils.data import Dataset
from transformers import PatchTSTConfig, PatchTSTForPrediction, TrainingArguments, Trainer
import numpy as np
import os

# --- 1. CONFIGURATION ---
CONTEXT_LENGTH = 512
FORECAST_HORIZON = 96
PATCH_LENGTH = 16

# --- 2. DATASET CLASS ---
class EirGridDataset(Dataset):
    def __init__(self, csv_path, flag='train'):
        self.df = pd.read_csv(csv_path)
        self.data_array = self.df['OT'].values.astype(float)
        
        # Standardization
        self.mean = np.mean(self.data_array)
        self.std = np.std(self.data_array)
        self.data_array = (self.data_array - self.mean) / self.std

        total_len = len(self.data_array)
        train_slice = int(total_len * 0.8) # 80% split
        
        if flag == 'train':
            self.data = self.data_array[:train_slice]
        else:
            self.data = self.data_array[train_slice:]
            
    def __len__(self):
        return len(self.data) - CONTEXT_LENGTH - FORECAST_HORIZON + 1

    def __getitem__(self, index):
        s_begin = index
        s_end = s_begin + CONTEXT_LENGTH
        r_begin = s_end
        r_end = r_begin + FORECAST_HORIZON
        
        seq_x = self.data[s_begin:s_end]
        seq_y = self.data[r_begin:r_end]

        return {
            "past_values": torch.tensor(seq_x, dtype=torch.float32).unsqueeze(-1),
            "future_values": torch.tensor(seq_y, dtype=torch.float32).unsqueeze(-1)
        }

# --- 3. MAIN EXECUTION ---
if __name__ == "__main__":
    # Load Data 
    data_path = 'data/ETTh1.csv' 
    
    if not os.path.exists(data_path):
        print(f"Error: {data_path} not found.")
        exit()

    print("Loading Datasets...")
    train_dataset = EirGridDataset(data_path, flag='train')
    test_dataset = EirGridDataset(data_path, flag='test')

    # Load Model Configuration
    config = PatchTSTConfig(
        num_input_channels=1,
        context_length=CONTEXT_LENGTH,
        prediction_length=FORECAST_HORIZON,
        patch_length=PATCH_LENGTH,
        stride=8,
        d_model=128,
        num_hidden_layers=3,
        num_attention_heads=4,
        dropout=0.2
    )

    # Initialize Model
    model = PatchTSTForPrediction(config)
    print("Model Initialized.")

    # Training Arguments
    training_args = TrainingArguments(
        output_dir="./results",
        overwrite_output_dir=True,
        learning_rate=0.001,
        num_train_epochs=10,
        per_device_train_batch_size=32,
        per_device_eval_batch_size=32,
        logging_steps=100,
        save_strategy="epoch",
        evaluation_strategy="epoch",
        load_best_model_at_end=True,
        use_cpu=False if torch.cuda.is_available() else True
    )

    # Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=test_dataset,
    )

    # Train
    print("Starting Training...")
    trainer.train()
    print("Training Complete.")
    
    # Save Final Model
    trainer.save_model("./final_model")
    print("Model saved to ./final_model")