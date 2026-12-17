# Indian Sign Language (ISL) Recognition System

**Real-Time Indian Sign Language Recognition Using Computer Vision and Deep Learning**

## 1. Project Overview

The Indian Sign Language (ISL) Recognition System is a computer vision-based application designed to reduce communication barriers between deaf or hard-of-hearing individuals and people who do not know sign language.

The system uses a laptop webcam to capture hand gestures, extract hand landmarks, and recognize Indian Sign Language alphabets and numbers using a trained machine learning model.

The recognized gestures are converted into readable text in real time.

The primary objective is to develop an accessible, lightweight and affordable communication system using computer vision and deep learning.

## 2. Project Highlights

| Feature | Details |
|---|---|
| Project Name | Indian Sign Language Recognition |
| Sign Language | Indian Sign Language (ISL) |
| Recognition Type | Static Hand Gesture Recognition |
| Total Classes | 35 |
| Model Accuracy | 99.25% Validation Accuracy |
| Hand Landmarks | 21 landmarks |
| Input Features | 63 coordinates (21 × 3) |
| Input Device | Laptop Webcam |
| Recognition | Real-Time |
| Deep Learning Framework | PyTorch |
| Computer Vision | OpenCV |
| Hand Tracking | MediaPipe |
| Programming Language | Python |
| Operating System | Windows |

## 3. Number of Recognized Signs

The trained model supports **35 different sign classes**.

These classes consist of:

- English alphabet signs (A–Z).
- Number signs (1–9).

Total: **26 alphabet classes + 9 number classes = 35 classes.**

The project uses a 35-class classification output.

Note: The exact gesture-to-label mapping should be checked against the project's label map before publishing the complete class list.

## 4. Model Performance

The project achieved the following reported validation result:

| Evaluation Metric | Result |
|---|---:|
| Validation Accuracy | 99.25% |
| Number of Output Classes | 35 |
| Training Samples | 42,745 |
| Hand Landmark Features | 63 |
| Hand Landmarks | 21 |

**Validation Accuracy: 99.25%**

The model achieved 99.25% accuracy on the validation dataset during training.

Important: Validation accuracy is not the same as real-world webcam accuracy. Independent test accuracy and per-class performance have not yet been established.

## 5. Technologies Used

### Python
Used as the primary programming language for model training, data processing and application development.

### OpenCV
Used for:
- Accessing the laptop webcam.
- Capturing real-time video frames.
- Image processing.
- Displaying recognized gestures.

### MediaPipe
Used for hand detection and landmark extraction.

MediaPipe identifies 21 keypoints on a detected hand.

### PyTorch
Used to develop and train the landmark-based neural network classifier.

### NumPy
Used for numerical calculations and processing landmark coordinates.

### Scikit-learn
Used for supporting machine learning and data-processing operations.

## 6. Model Architecture

The project uses a hand-landmark-based classification approach.

**Processing Pipeline:**

1. Webcam captures the user's hand gesture.
2. OpenCV reads the video frames.
3. MediaPipe detects the hand.
4. The system extracts 21 hand landmarks.
5. Each landmark contains X, Y and Z coordinates.
6. The coordinates are converted into 63 numerical features.
7. The trained PyTorch model predicts one of 35 classes.
8. The predicted sign is displayed as readable text.

### Feature Extraction

Each hand contains:

- 21 landmark points.
- X coordinate.
- Y coordinate.
- Z coordinate.

Total input features:

21 × 3 = 63 features.

### Model Output

The classifier produces predictions across 35 classes.

## 7. Dataset Information

The project uses an Indian Sign Language image dataset.

Dataset characteristics:

- 35 gesture classes.
- Alphabet and number categories.
- 42,745 reported training samples.
- Organized class-wise for supervised learning.

The dataset is used to train the recognition model to distinguish between different hand gestures.

## 8. Project Structure

```text
ISL_Image_Project/
│
├── dataset/
│   └── indian/
│       ├── 1/
│       ├── 2/
│       ├── ...
│       ├── A/
│       ├── B/
│       └── ...
│
├── data/
│   └── label_map.npy
│
├── models/
│   └── model_landmarks.pt
│
├── scripts/
│   ├── generate_sample_images.py
│   ├── run_quick_inference.py
│   ├── train_landmark_model.py
│   ├── train_oneclass_A.py
│   ├── train_quick_sklearn.py
│   ├── train_quick_subset.py
│   └── webcam_inference.py
│
└── README.md
```

*Folder names and model paths should be adjusted to match the final project directory.*

## 9. Installation and Setup

### Step 1: Clone or download the project

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

Alternatively, download the project ZIP and extract it.

### Step 2: Open the project in VS Code

Open the project folder in Visual Studio Code.

### Step 3: Create a virtual environment

```powershell
python -m venv .venv
```

### Step 4: Activate the environment

```powershell
.\.venv\Scripts\Activate.ps1
```

### Step 5: Install dependencies

```powershell
pip install opencv-python mediapipe numpy torch scikit-learn
```

Use compatible package versions for your Python environment.

## 10. Model Training

To train the landmark-based model:

```powershell
python .\scripts\train_landmark_model.py
```

The training script processes the dataset, extracts or uses hand landmark features, trains the classifier and saves the trained model.

## 11. Run Real-Time Recognition

Connect your laptop webcam and execute:

```powershell
python .\scripts\webcam_inference.py
```

The application will:

- Open the laptop camera.
- Detect hand gestures.
- Extract hand landmarks.
- Predict the corresponding sign.
- Display the recognized alphabet or number.

Press `Q` to close the webcam window, if supported by the running script.

## 12. Applications

1. Communication between deaf individuals and non-sign-language users.
2. Educational assistance for learning Indian Sign Language.
3. Assistive technology applications.
4. Human-computer interaction.
5. Accessibility-focused computer vision systems.

## 13. Current Limitations

- The current system focuses on static hand gestures.
- Continuous sentence-level sign language recognition is not implemented.
- Dynamic gestures requiring movement over time are outside the current model's scope.
- Recognition may be affected by lighting, camera quality and hand positioning.
- Real-world accuracy requires separate testing.

## 14. Future Enhancements

- Add dynamic sign recognition.
- Convert recognized signs into complete sentences.
- Integrate text-to-speech functionality.
- Add speech-to-text functionality.
- Support two-hand gestures.
- Develop a mobile application.
- Expand the vocabulary beyond the existing 35 classes.
- Improve recognition under different lighting conditions.

## 15. Project Objective

The ultimate objective of this project is to build an affordable and accessible communication bridge between the deaf community and people who do not understand Indian Sign Language.

By combining computer vision, hand landmark detection and deep learning, this project demonstrates how AI can be used to develop practical assistive technologies.

---

**Project:** Indian Sign Language Recognition System  
**Domain:** Artificial Intelligence | Machine Learning | Computer Vision  
**Framework:** PyTorch  
**Recognition Classes:** 35  
**Reported Validation Accuracy:** 99.25%
