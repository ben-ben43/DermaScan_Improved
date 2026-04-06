# Skin Scan AI - Deep Learning Dermoscopy Assistant

This project is a complete end-to-end machine learning pipeline and web application designed to predict skin cancer risk from dermoscopic images using the HAM10000 dataset.

## Features
- **3-Tier Risk Classification:** Maps 7 skin lesion types into an easy-to-understand risk level: `Cancer`, `Potential Cancer`, and `Not Cancer`.
- **Advanced Model:** Uses Transfer Learning with a PyTorch EfficientNet-B3 backbone, augmented data, and class weighting to address the severe dataset imbalance.
- **Modern Web Interface:** A Flask-powered web app with an aesthetic HTML/JS dashboard featuring drag-and-drop uploads, live previews, and interactive confidence charting (via Chart.js).

## Project Setup

### 1. Requirements
Ensure you have Python installed. The main dependencies are:
- `torch`, `torchvision` (PyTorch for deep learning)
- `pandas`, `scikit-learn` (Data manipulation)
- `flask` (Web Server)
- `Pillow`, `matplotlib`, `seaborn` (Image processing and visualization)

Install them via:
```bash
pip install torch torchvision pandas scikit-learn flask pillow matplotlib seaborn
```

### 2. Dataset Preparation
Ensure you have the HAM10000 dataset downloaded and extracted in the root of the project structure folder. Wait for the initial EDA script to split the dataset.

### 3. Model Training
To train the EfficientNet-B3 transfer learning model from scratch, run:
```bash
python train_model.py
```
This will run for 15 epochs, saving the best iteration to `best_model.pth`. Training curves are exported to `training_curves.png`.

### 4. Model Evaluation
To generate metrics like classification reports and a visual confusion matrix (`confusion_matrix.png`):
```bash
python evaluate_model.py
```

### 5. Running the Web App
Start the Flask server:
```bash
python app.py
```
Then navigate to `http://localhost:5000` in your web browser. Upload an image to see the model's top prediction and the confidence chart across all risk classes.

## Medical Disclaimer
> **Warning**: *This application is strictly for educational and research purposes.* It is not intended to be a substitute for professional medical advice, diagnosis, or treatment. Always seek the advice of your physician or other qualified health provider with any questions you may have regarding a medical condition.
