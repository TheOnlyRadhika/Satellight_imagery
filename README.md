# House Price Prediction: A Multi-Modal Approach using ResNet50

This project implements a **Multi-Modal Regression** system to predict house prices by fusing structured tabular data (measurable property attributes) with unstructured satellite imagery (neighborhood context). By leveraging **Transfer Learning** and **Regularized Regression**, the model captures a holistic view of property valuation.



## 📌 Project Overview
Traditional housing models often miss the "visual appeal" or "environmental context" of a location. This project uses satellite images sourced via **ESRI** to extract spatial features—such as greenery, urban density, and plot characteristics—to complement standard numerical features.

### 📊 Dataset Statistics
* **Training Samples:** ~16,000 structured records.
* **Satellite Images:** 7,000 high-resolution images (ESRI).
* **Test Samples:** ~5,500 records.

---

## 🏗️ Technical Architecture

### 1. Visual Feature Extraction
We utilized the **ResNet50** architecture, pre-trained on ImageNet, as a fixed feature extractor. 
* **Process:** The final classification head was removed, and the 2,048-dimensional vector from the Global Average Pooling layer was extracted.
* **Script:** `extract_features.py`



### 2. Preprocessing & Pipelines
To maintain strict experimental integrity and prevent data leakage, we utilized **Scikit-Learn Pipelines**.
* **Test Synchronization:** The `test_preprocess.ipynb` ensures the ~5,500 test samples undergo identical scaling and encoding transformations as the training set.
* **Fusion:** `combine_feature.py` concatenates the 2,048 visual features with the tabular parameters into a single multi-modal dataset.

### 3. Model Training
We conducted a comparative study across several algorithms:
* **LightGBM** & **Random Forest Regressor** (Ensemble methods).
* **Ridge Regression** (Linear model with $L_2$ regularization).

---

## 📈 Results & Selection
After evaluation in `modeltraining.ipynb`, **Ridge Regression** was selected as the final model. 

**Selection Reasoning:**
While the multi-modal dataset showed an enhancement in predictive power over the baseline tabular data, Ridge Regression predicted nearly the same $R^2$ score for both configurations. It was chosen for its ability to:
1. Handle the high-dimensional feature space (2,000+ features) effectively.
2. Provide a stable, generalized prediction without the overfitting risks often associated with complex ensemble models on wide datasets.

---

## 📁 Project Structure
* `data/`: Contains CSV files and the ESRI satellite image repository.
* `extract_features.py`: CNN-based feature extraction logic.
* `test_preprocess.ipynb`: Preprocessing workflow for the test excel file.
* `combine_feature.py`: Script for feature concatenation.
* `model_training.ipynb`: Main workspace for training Ridge, RF, and LightGBM.

---

## 🛠️ Installation & Usage

1. **Clone the repository:**
   ```bash
   git clone https://github.com/TheOnlyRadhika/Satellight_imagery.git
2. **Install Dependencies:**

```bash
pip install pandas numpy scikit-learn tensorflow lightgbm openpyxl-python
```

3. **Workflow**

 1. Run `test_preprocess.ipynb` to prepare the test dataset.
 2. Run `python extract_features.py` to process satellite images.
 3. Run `python combine_feature.py` to merge datasets.
 4. Open `model_training.ipynb` to execute the final training and comparison.


##  Technologies Used

###  Deep Learning
- ResNet50 (TensorFlow / Keras)

### Machine Learning
- Scikit-Learn  
  - Pipelines  
  - Ridge Regression  
  - Random Forest  
- LightGBM

###  Data Sourcing
- ESRI Satellite Imagery

### Data Handling
- Pandas  
- NumPy  
- OpenPyXL


