# 🚀 Antigravity - Desert Segmentation AI

Antigravity is a semantic segmentation system designed for precise, pixel-level understanding of off-road desert environments. 

## 📁 Repository Structure

```
├── .streamlit/
│   └── config.toml           # UI Theme config (Dark Desert)
├── app.py                    # Streamlit Landing Page & UI
├── train.py                  # PyTorch model training pipeline
├── test.py                   # Model inference and evaluation script
├── README.md                 # This file
├── data/                     # Dataset folder (mocked for demo)
│   ├── images/
│   └── masks/
└── models/                   # Saved model weights
```

## 🛠️ Tech Stack
- **Machine Learning**: PyTorch, TorchVision (DeepLabV3 ResNet50)
- **Image Processing**: OpenCV, PIL, NumPy
- **Frontend / Interface**: Streamlit

## 🚀 Setup Instructions

1. **Install Dependencies**:
   ```bash
   pip install torch torchvision numpy opencv-python pillow streamlit
   ```

2. **Run the Landing Page (Demo)**:
   This will launch the Mission Control Streamlit UI.
   ```bash
   streamlit run app.py
   ```

3. **Train the Model**:
   Run the training loop logic which logs IoU metrics per epoch.
   ```bash
   python train.py
   ```

4. **Run Inference & Testing**:
   Load trained weights and evaluate performance on a test point.
   ```bash
   python test.py
   ```

## 📊 Classes
- **Ground** (Sand) - `#C2956C`
- **Trees** (Neon Green) - `#00FF00`
- **Rocks** (Grey) - `#A9A9A9`
- **Sky** (Cyan) - `#00FFFF`
- **Grass** (GreenYellow) - `#ADFF2F`
- **Bushes** (LimeGreen) - `#32CD32`
