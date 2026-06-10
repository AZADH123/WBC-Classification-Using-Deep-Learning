# White Blood Cell (WBC) Classification Using Hand-Crafted Features

[![MATLAB](https://img.shields.io/badge/Language-MATLAB-orange.svg)](https://www.mathworks.com/products/matlab.html)
[![Dataset](https://img.shields.io/badge/Dataset-Kaggle%20Blood%20Cells-blue.svg)](https://www.kaggle.com/datasets/paultimothymooney/blood-cells)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

An implementation of White Blood Cell (WBC) classification using hand-crafted **Local Binary Patterns (LBP)** texture features extracted from the **HSV saturation plane** and classified using **Cosine Similarity**. 

---

## 📌 Project Overview

White Blood Cells (leukocytes) play a critical role in the immune system. Accurately identifying different cell types from blood smear images is vital for diagnosing various blood disorders, infections, and leukemia. 

This project implements a baseline pipeline in MATLAB to classify WBCs into four primary subtypes:
1. **Neutrophils**: The most common WBC, typically characterized by a multi-lobed nucleus (2–5 lobes).
2. **Monocytes**: Large cells with a single, kidney- or bean-shaped nucleus.
3. **Eosinophils**: Cells with a bi-lobed nucleus and distinct cytoplasmic granules.
4. **Lymphocytes**: Smaller cells with a large, dense, circular nucleus occupying most of the cell body.

---

## ⚙️ Methodology & Pipeline

The classification workflow consists of the following key stages:

```mermaid
graph TD
    A[Input RGB Image] --> B[Convert to HSV Space]
    B --> C[Extract Saturation Plane Hsv(:,:,2)]
    C --> D[Extract LBP Features 1x59 Vector]
    D --> E[Compute Cosine Similarity with Mean Templates]
    E --> F[Classify maximum similarity]
    F --> G[Predicted WBC Class]
```

### 1. Preprocessing (Color Space Conversion)
To focus on the nucleus and granulocyte features without being biased by illumination variations, raw RGB images are converted to the **HSV (Hue, Saturation, Value)** color space using:
```matlab
Ihsv = rgb2hsv(I);
```
The **Saturation Plane** (`Ihsv(:,:,2)`) is selected because it provides the highest contrast between the WBC nucleus/cytoplasm structures and the surrounding red blood cells.

### 2. Feature Extraction (Local Binary Patterns)
Texture features are extracted from the saturation plane using Local Binary Patterns (LBP). By default, MATLAB's uniform LBP yields a **59-dimensional feature vector** for each image:
```matlab
features = extractLBPFeatures(Ihsv(:,:,2));
```

### 3. Template Creation (Average Feature Vectors)
For each of the four WBC classes, a training set of $N = 250$ images is processed to extract their LBP feature vectors. A column-wise average vector ($1 \times 59$) is computed for each class to serve as a class template:
```matlab
mean_feature_vector = mean(class_features, 1);
```

### 4. Classification (Cosine Similarity Matching)
A query image's feature vector is compared against the four class templates using the Cosine Similarity metric:
$$\text{Cosine Similarity}(x, y) = \frac{x \cdot y}{\|x\| \|y\|}$$

The class template that yields the highest similarity is predicted as the cell type.

---

## 🖼️ Visual Tour

### Data Samples (Raw Images)

| Class | Eosinophil | Lymphocyte | Monocyte | Neutrophil |
| :---: | :---: | :---: | :---: | :---: |
| **Image** | ![Eosinophil](Image%20Samples/Eosinophil%20(1).jpg) | ![Lymphocyte](Image%20Samples/Lymphocyte%20(1).jpg) | ![Monocyte](Image%20Samples/Monocyte%20(1).jpg) | ![Neutrophil](Image%20Samples/Neutrophil%20(1).jpg) |

### Preprocessing Steps

| Class | Eosinophil | Lymphocyte | Monocyte | Neutrophil | Description |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **HSV Image** | ![Eosinophil HSV](HSV%20Images/E-HSV.jpg) | ![Lymphocyte HSV](HSV%20Images/L-HSV.jpg) | ![Monocyte HSV](HSV%20Images/M-HSV.jpg) | ![Neutrophil HSV](HSV%20Images/N-HSV.jpg) | Obtained via `rgb2hsv(Img)` |
| **Saturation Plane** | ![Eosinophil Sat](HSV%20Images/HSV-2-E.jpg) | ![Lymphocyte Sat](HSV%20Images/HSV-2-L.jpg) | ![Monocyte Sat](HSV%20Images/HSV-2-M.jpg) | ![Neutrophil Sat](HSV%20Images/HSV-2-N.jpg) | Extracted Saturation (`Ihsv(:,:,2)`) plane |

---

## 📁 Codebase Directory Map

- **[wbc_evaluation.mlx](file:///c:/Users/hp/OneDrive/Documents/GitHub/WBC-Classification-Using-Deep-Learning/wbc_evaluation.mlx)**: The main MATLAB Live Script containing the pipeline setup, training template generation, test evaluations, and performance report generation.
- **[predict_class.m](file:///c:/Users/hp/OneDrive/Documents/GitHub/WBC-Classification-Using-Deep-Learning/predict_class.m)**: Logic to compute the LBP features of a query image and classify it based on the maximum cosine similarity.
- **[Cosine.m](file:///c:/Users/hp/OneDrive/Documents/GitHub/WBC-Classification-Using-Deep-Learning/Cosine.m)**: Core helper function computing the cosine similarity between two vectors.
- **[get_features.m](file:///c:/Users/hp/OneDrive/Documents/GitHub/WBC-Classification-Using-Deep-Learning/get_features.m)**: Helper function to batch-extract LBP features from images in a specified directory.
- **[get_class_counts.m](file:///c:/Users/hp/OneDrive/Documents/GitHub/WBC-Classification-Using-Deep-Learning/get_class_counts.m)**: Helper script to predict classes for all test images in a directory.
- **[get_class_acc.m](file:///c:/Users/hp/OneDrive/Documents/GitHub/WBC-Classification-Using-Deep-Learning/get_class_acc.m)**: Metric helper function to evaluate classification performance.

---

## 📊 Performance Analysis

The evaluation was conducted on a balanced test set containing **250 images per class** (totaling 1,000 test images).

### 1. Confusion Matrix
The actual predictions from the evaluation run yield the following confusion matrix:

| Actual \ Predicted | Neutrophil | Monocyte | Eosinophil | Lymphocyte | Total |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **Neutrophil** | **15** | 111 | 18 | 106 | 250 |
| **Monocyte** | 12 | **141** | 10 | 87 | 250 |
| **Eosinophil** | 11 | 109 | **22** | 108 | 250 |
| **Lymphocyte** | 6 | 58 | 19 | **167** | 250 |
| **Total Predicted** | 44 | 419 | 69 | 468 | **1000** |

* **Overall Accuracy**: **`34.50%`** ($\frac{15 + 141 + 22 + 167}{1000}$)

### 2. Comparison of Metrics

The code implements a custom classification accuracy helper (`get_class_acc.m`) which uses:
$$\text{Class Accuracy} = \frac{\text{TP} + (\text{RowSum} + \text{ColSum})}{\text{Total}}$$

This custom metric is mathematically flawed as it counts True Positives multiple times and artificially inflates class performance metrics (e.g. Lymphocyte accuracy displays as **88.50%** despite actual recall being only **66.80%** and precision **35.70%**). 

Here is a comparison between the **Custom Metric** printed by the code and the **Standard Machine Learning Metrics** (Precision, Recall, F1-Score, and Standard Accuracy):

| WBC Class | Custom Accuracy (Code) | Standard Precision | Standard Recall (Sensitivity) | F1-Score | Standard Accuracy ($\frac{\text{TP+TN}}{\text{Total}}$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Neutrophil** | 30.90% | 34.09% | 6.00% | 10.20% | 73.60% |
| **Monocyte** | 81.00% | 33.65% | 56.40% | 42.15% | 61.30% |
| **Eosinophil** | 34.10% | 31.88% | 8.80% | 13.84% | 72.50% |
| **Lymphocyte** | 88.50% | 35.68% | 66.80% | 46.52% | 61.60% |

---

## ⚠️ Limitations of the Hand-Crafted Feature Approach

The overall accuracy of **34.50%** is relatively low. This stems from several fundamental limitations:
1. **Grayscale-only Texture (LBP)**: LBP operates on the grayscale saturation plane. However, WBC classification heavily relies on **color information** (e.g., Eosinophils have bright orange/red granules, whereas Neutrophils have pinkish/neutral granules). Ignoring the Hue and Value planes removes these diagnostic differences.
2. **Morphological Features Ignored**: LBP measures local textures but cannot capture global structural shapes, such as whether a nucleus is single-lobed (Monocytes, Lymphocytes) or multi-lobed (Neutrophils, Eosinophils).
3. **Noisy Labeling**: The Kaggle [labels.csv](labels.csv) dataset contains significant labeling noise. Multiple images are marked with multiple classes (e.g., `NEUTROPHIL, EOSINOPHIL`), or left blank entirely.
4. **Outliers & Mislabeled Domains**: Several images in the dataset belong to incorrect classes or contain heavy debris that distorts the hand-crafted feature vectors.
   
   *Noisy image samples from the dataset:*
   - **Eosinophil Outlier**: ![Eosinophil Dummy](Dummy%20data%20samples/dummy_Eosinophil.jpg)
   - **Monocyte Outlier**: ![Monocyte Dummy](Dummy%20data%20samples/Monocyte_dummy.jpg)
   - **Neutrophil Outlier**: ![Neutrophil Dummy](Dummy%20data%20samples/dummy_Neutrophil.jpg)

---

## 🚀 Future Roadmap: Transitioning to Deep Learning

As the repository name suggests (**WBC-Classification-Using-Deep-Learning**), migrating from hand-crafted LBP features to **Deep Learning (Convolutional Neural Networks)** is the key step to achieving high-performance diagnostic accuracy (>95%).

### Recommended Migration Path

1. **Implement a CNN Baseline in MATLAB**:
   Use the MATLAB Deep Learning Toolbox to quickly define and train a simple CNN:
   ```matlab
   layers = [
       imageInputLayer([120 120 3])
       convolution2dLayer(3, 8, 'Padding', 'same')
       batchNormalizationLayer
       reluLayer
       maxPooling2dLayer(2, 'Stride', 2)
       fullyConnectedLayer(4)
       softmaxLayer
       classificationLayer
   ];
   ```
2. **Transfer Learning**:
   Leverage pre-trained architectures (e.g., **MobileNetV2**, **ResNet-50**, or **SqueezeNet**) fine-tuned on the WBC dataset. This yields significantly better feature representation by capturing hierarchical geometric and color patterns.
3. **Data Augmentation**:
   To handle class variations and prevent overfitting, apply translation, rotation, scaling, and reflection during training.
