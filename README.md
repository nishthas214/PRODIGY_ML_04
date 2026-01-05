# PRODIGY_ML_04: Hand Gesture Recognition Model

This repository contains the solution for **Task 04** of the Machine Learning Internship at **Prodigy InfoTech**.

---

## 📄 Project Overview

The objective of this project is to develop a **hand gesture recognition model** that can accurately identify and classify different hand gestures from image data. This technology is fundamental for enabling intuitive **human-computer interaction** and **gesture-based control systems**.

The model is built using a **Convolutional Neural Network (CNN)** implemented in **TensorFlow/Keras**. It is trained on the **LeapGestRecog dataset** to recognize **10 distinct hand gestures** (e.g., palm, fist, thumb, etc.).

---

## 📊 Dataset

- **Dataset Name:** LeapGestRecog  
- **Source:** Kaggle – Hand Gesture Recognition Database  
  https://www.kaggle.com/gti-upm/leapgestrecog  
- **Description:**  
  The dataset contains approximately **20,000 images** of **10 different hand gestures** performed by **10 different subjects**.  
  Images are captured in **near-infrared (grayscale)** format.

---

## 🛠️ Tech Stack

- **Python**
- **TensorFlow / Keras** – Deep Learning Framework
- **OpenCV** – Image Preprocessing
- **NumPy** – Numerical Operations
- **Matplotlib** – Visualization
- **Scikit-learn** – Model Evaluation

---

## 📂 Project Structure

```text
├── leapGestRecog/            # Dataset folder (downloaded from Kaggle)
├── hand_gesture_model.ipynb  # Jupyter Notebook with training & evaluation code
├── README.md                 # Project documentation
└── requirements.txt          # Dependencies
```

---

## 🚀 How to Run

### 1️⃣ Clone the Repository

```bash
git clone https://github.com/your-username/PRODIGY_ML_04.git
cd PRODIGY_ML_04
```

### 2️⃣ Install Dependencies

```bash
pip install tensorflow opencv-python matplotlib numpy scikit-learn
```

### 3️⃣ Dataset Setup

1. Download the dataset from Kaggle  
2. Extract the `leapGestRecog` folder into the project directory

### 4️⃣ Run the Notebook

- Open `hand_gesture_model.ipynb`
- Run all cells to train the model and visualize predictions

---

## 🧠 Model Architecture

The CNN model consists of:

- **3 Convolutional Layers** – Feature extraction (edges, shapes, patterns)
- **MaxPooling Layers** – Down-sampling feature maps
- **Flatten Layer** – Converts 2D feature maps to a 1D vector
- **Dense Layers** – Fully connected layers for classification
- **Dropout Layers** – Prevent overfitting

---

## 📈 Results

- **Accuracy:** Achieves **>99% accuracy** on the test set  
- **Recognized Classes (10):**
  - Palm
  - L
  - Fist
  - Fist_moved
  - Thumb
  - Index
  - OK
  - Palm_moved
  - C
  - Down

---

## 🤝 Acknowledgment

Special thanks to **Prodigy InfoTech** for providing this opportunity to learn and apply machine learning and computer vision techniques.

---

## 👩‍💻 Author

**Nishtha S**  
**Machine Learning Intern @ Prodigy InfoTech**
