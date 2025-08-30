# Binary Classification with Custom CNN (Images & Video/Live Camera)

This project implements a **binary classification system** using a **custom Convolutional Neural Network (CNN)**. The model is designed to classify two classes (e.g., "chair" vs "back") from images, video files, and live camera feeds.

---

## 🚀 Features

- **Custom CNN Architecture**: Designed and trained from scratch using TensorFlow/Keras.
- **Flexible Input**: Supports classification from:
  - **Static images**
  - **Video files** (video frames are extracted and used as data)
  - **Live camera feed** (real-time prediction)
- **End-to-End Pipeline**:
  - Video recording and automatic frame extraction.
  - Image preprocessing (cropping, resizing, grayscale conversion, augmentation).
  - Dataset splitting (train/val/test).
  - Model training, evaluation, and saving.
  - Real-time prediction with webcam.
- **High Accuracy**: Achieves strong performance with optimized preprocessing and augmentation.


---

## 🏗️ How It Works

1. **Data Preparation**
   - Record a video and extract frames as images.
   - Organize images into class folders (e.g., `chair/`, `back/`).
   - Preprocess images: crop, resize (512x512), convert to grayscale, and augment.

2. **Model Training**
   - Custom CNN built and trained on the processed dataset.
   - Data split into training, validation, and test sets.

3. **Evaluation**
   - Model evaluated on test data for accuracy and loss.

4. **Prediction**
   - Use the trained model to classify:
     - Single images
     - Video frames
     - Live camera feed (real-time)

---

## 🖥️ Usage

- **Train the Model**: Run all cells in `chairClassification.ipynb`.
- **Real-Time Prediction**: Run `binaryfromvedio.py` to classify from your webcam.
- **Custom Prediction**: Use the provided code to predict on any image or video frame.

---

## 🛠️ Requirements

- Python 3.x
- TensorFlow/Keras
- OpenCV
- NumPy
- scikit-learn

Install dependencies:
```bash
pip install tensorflow opencv-python numpy scikit-learn

📹 Data Collection
Record your own video for data collection.
Use the provided scripts to extract frames and preprocess them for training.
📄 License
This project is for educational and research purposes.

Author: Megersa Daraje
```

