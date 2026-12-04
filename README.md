#Skin Lesion Classification using Deep Learning

A deep learning project that classifies skin lesion images into seven categories using the HAM10000 dataset and MobileNetV2 transfer learning.

## Project Overview

Skin lesions can have different visual characteristics, making image-based classification a challenging computer vision task.

This project develops a multiclass image classification model using Convolutional Neural Networks (CNNs) and transfer learning with MobileNetV2.

The model takes a skin lesion image as input and predicts one of seven lesion categories.

## Project Objectives

- Explore and understand the HAM10000 skin lesion dataset.
- Perform data preprocessing and exploratory data analysis (EDA).
- Develop an image classification model using MobileNetV2.
- Apply transfer learning and fine-tuning.
- Evaluate model performance using classification metrics.
- Develop an interactive web application using Streamlit.

## Dataset

**HAM10000 – Human Against Machine with 10,000 Training Images**

The dataset contains 10,015 dermatoscopic images belonging to seven classes.

| Class | Description |
|---|---|
| akiec | Actinic keratoses and intraepithelial carcinoma |
| bcc | Basal cell carcinoma |
| bkl | Benign keratosis-like lesions |
| df | Dermatofibroma |
| mel | Melanoma |
| nv | Melanocytic nevi |
| vasc | Vascular lesions |

**Dataset distribution:**
- Total images: 10,015
- Training: 7,116
- Validation: 1,458
- Testing: 1,441

The dataset was divided using lesion-level grouping to prevent images belonging to the same lesion from appearing across different data splits.

The dataset images are not included in this repository.

## Technologies Used

- Python
- TensorFlow / Keras
- MobileNetV2
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- Streamlit
- Google Colab

## Project Methodology

### 1. Data Preprocessing

- Loaded image metadata and image files.
- Handled missing values in metadata.
- Mapped seven lesion categories into numerical labels.
- Resized images to 224 × 224 pixels.
- Applied MobileNetV2 preprocessing.
- Created training, validation and test datasets.
- Used class weights to address class imbalance.

### 2. Exploratory Data Analysis (EDA)

- Analysed the distribution of lesion categories.
- Visualised class imbalance.
- Explored image characteristics.
- Examined sample images from different lesion categories.

### 3. Model Development

**MobileNetV2 with Transfer Learning**

MobileNetV2 is a pretrained convolutional neural network that uses efficient architecture and depthwise separable convolutions.

Transfer learning was used to leverage features learned from a large image dataset rather than training an entire CNN from scratch.

The pretrained MobileNetV2 base was combined with additional classification layers to predict seven skin lesion categories.

### 4. Fine-Tuning

Fine-tuning was performed by unfreezing selected layers of the pretrained MobileNetV2 model and training them on the skin lesion dataset.

This allowed the model to adapt its learned image features to the target classification task.

The original and fine-tuned models were evaluated using the same test dataset.

## Model Performance

### Original Model vs Fine-Tuned Model

| Metric | Original Model | Fine-Tuned Model |
|---|---:|---:|
| Test Accuracy | 70.65% | **71.83%** |
| Test Loss | 0.8313 | **0.8147** |

The fine-tuned model achieved an improvement of 1.18 percentage points in test accuracy compared with the original model.

**Selected Final Model:** `fine_tuned_best_model.keras`

## Web Application

An interactive web application was developed using Streamlit.

Users can:
- Upload a skin lesion image.
- Preview the uploaded image.
- Generate a predicted lesion category.
- View the prediction confidence.
- View probabilities for all seven classes.

The application uses the fine-tuned MobileNetV2 model.

## Project Structure

```text
ham10000-skin-lesion-classification/
│
├── README.md
├── app.py
├── class_names.json
├── fine_tuned_best_model.keras
├── requirements.txt
├── .gitignore
│
├── notebooks/
│   └── skin_lesion_classification.ipynb
│
└── results/
    ├── plots/
    └── screenshots/
```

## How to Run the Project

### 1. Clone the repository

```bash
git clone https://github.com/YOUR-USERNAME/ham10000-skin-lesion-classification.git
```

### 2. Navigate to the project folder

```bash
cd ham10000-skin-lesion-classification
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit application

```bash
streamlit run app.py
```

The application will open in your local browser.

Make sure the model file and `class_names.json` are in the same directory as `app.py`.

## Limitations

- The dataset has an imbalanced distribution across the seven classes.
- Classification performance varies between lesion categories.
- Visual similarity between different lesion types can make classification challenging.
- The model's performance on external clinical images has not been established.
- Further validation using diverse, independent datasets is necessary.

## 🏁 Conclusion

This project demonstrates the application of deep learning and transfer learning for multiclass skin lesion image classification.

MobileNetV2 provided a pretrained feature extraction base, while fine-tuning helped adapt the model to the HAM10000 dataset.

The final fine-tuned model achieved 71.83% test accuracy.

The project also demonstrates an end-to-end machine learning workflow, from data preprocessing and exploratory analysis to model development, evaluation and web application deployment.

## Author

**Megha Abraham**

Advanced Program in Data Science

##Disclaimer

This project is developed for educational and academic purposes only. It is not a medical diagnostic tool and must not be used to diagnose skin conditions or make medical decisions. Always consult a qualified healthcare professional about skin concerns.
