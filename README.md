# Skin Cancer Detection Using Deep Learning

## Project Overview

This project implements a deep learning-based skin lesion classification system using **MobileNetV2 Transfer Learning** and the **HAM10000 dataset**.

The application allows users to upload a skin lesion image through a Streamlit web interface and view the model's predicted class and class-wise prediction scores.

This project is developed for educational and research purposes.

## Technologies Used

- Python
- TensorFlow and Keras
- MobileNetV2
- Streamlit
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- Seaborn
- Pillow

## Dataset

The project uses the HAM10000 (Human Against Machine with 10000 training images) dataset.

It contains seven skin lesion categories:

| Class | Description |
|---|---|
| AKIEC | Actinic keratoses and intraepithelial carcinoma |
| BCC | Basal cell carcinoma |
| BKL | Benign keratosis-like lesions |
| DF | Dermatofibroma |
| MEL | Melanoma |
| NV | Melanocytic nevi |
| VASC | Vascular lesions |

The dataset is not included in this repository because of its size. Obtain it from an authorized dataset source and organize it according to the project structure.

## Model Architecture

- Base model: MobileNetV2
- Learning approach: Transfer Learning
- Input image size: 224 × 224
- Number of output classes: 7
- Framework: TensorFlow/Keras

## Model Performance

Initial evaluation on the independent test set:

| Metric | Result |
|---|---:|
| Test Accuracy | 56.74% |
| Macro F1-score | 0.35 |
| Weighted F1-score | 0.61 |

These are preliminary results. Performance varies considerably across classes, particularly because of class imbalance.

## Project Structure

```text
skin-cancer-detection-using-deep-learning/
│
├── models/
│   ├── skin_cancer_model.keras
│   ├── class_names.json
│   └── confusion_matrix.png
│
├── static/
├── uploads/
├── dataset/                 # Not included in GitHub
├── original_dataset/        # Not included in GitHub
│
├── app.py
├── train.py
├── evaluate.py
├── predict.py
├── prepare_dataset.py
├── check_dataset.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/skin-cancer-detection-using-deep-learning.git
cd skin-cancer-detection-using-deep-learning
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Prepare the dataset

Download the HAM10000 dataset and arrange it using the dataset preparation script.

```bash
python prepare_dataset.py
python check_dataset.py
```

The expected dataset structure is:

```text
dataset/
├── train/
├── validation/
└── test/
```

Each split should contain the seven class folders.

### 5. Train the model

```bash
python train.py
```

### 6. Evaluate the model

```bash
python evaluate.py
```

### 7. Run the Streamlit application

```bash
streamlit run app.py
```

Open the local address displayed in your terminal, usually:

`http://localhost:8501`

## Features

- Skin lesion image upload
- Image preprocessing
- MobileNetV2-based classification
- Seven-class prediction
- Class-wise prediction scores
- Confusion matrix and evaluation metrics
- Interactive Streamlit interface

## Future Improvements

- Improve minority-class classification performance
- Experiment with additional data augmentation
- Fine-tune pretrained model layers
- Compare different CNN architectures
- Improve model generalization
- Deploy the application online

## Disclaimer

This application is an educational and research prototype. It is not clinically validated and must not be used to diagnose skin cancer or guide medical decisions. Always consult a qualified dermatologist for medical assessment.

## Author

Developed as a deep learning project focused on skin lesion image classification.