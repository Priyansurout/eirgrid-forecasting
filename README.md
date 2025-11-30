

```markdown
# ⚡ EirGrid Electricity Demand Forecaster (PatchTST)

This project implements a **Time Series Transformer (PatchTST)** to forecast electricity demand for the Irish Power Grid (EirGrid). It is trained from scratch using PyTorch and the Hugging Face Transformers library.

## 🎯 Project Goal
To accurately predict the next **96 hours (4 days)** of electricity load based on the past **512 hours (21 days)** of historical data.

## 🧠 Model Architecture
* **Model:** PatchTST (Patch Time Series Transformer)
* **Context Window:** 512 Hours
* **Forecast Horizon:** 96 Hours
* **Training Data:** EirGrid System Data (2024-2025)
* **Performance:** Achieved extremely low loss (MSE ~0.16) after just 10 epochs.

## 📊 Results
The model successfully captures complex daily and weekly seasonality patterns.

![Forecast Demo](images/forecast_demo.png)

> *Red line = AI Forecast | Green line = Actual Truth*

## 🎥 Live Demo
See the model forecasting in real-time with a rolling window:
[Watch the Video Demo](images/eirgrid_forecast.mp4)

## 🚀 Quick Start

1. **Install Requirements:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Train the Model:**
   ```bash
   python train.py
   ```

3. **Use Pre-trained Weights:**
   This model is available on the Hugging Face Hub:
   [🤗 Priyansu19/patchtst-eirgrid-forecaster](https://huggingface.co/Priyansu19/patchtst-eirgrid-forecaster)

   ```python
   from transformers import PatchTSTForPrediction
   model = PatchTSTForPrediction.from_pretrained("Priyansu19/patchtst-eirgrid-forecaster")