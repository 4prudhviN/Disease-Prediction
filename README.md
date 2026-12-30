# Disease Prediction from Medical Data

**CodeAlpha Machine Learning Internship — Task 4**

An educational machine-learning project that trains classifiers on the Wisconsin Diagnostic Breast Cancer (WDBC) dataset and provides a Streamlit interface for exploring model performance and sample predictions.

> **Important:** This project is for education and demonstration only. It is not a medical device, does not provide a diagnosis, and must not be used for screening, treatment, or other healthcare decisions.

## 1. Project overview

- **Problem type:** Binary classification
- **Dataset:** Wisconsin Diagnostic Breast Cancer (WDBC)
- **Dataset size:** 569 samples and 30 numeric features
- **Target classes:** malignant and benign
- **Models:** Random Forest and Logistic Regression
- **Preprocessing:** StandardScaler inside a scikit-learn Pipeline
- **Evaluation:** Accuracy, precision, recall, F1-score, ROC-AUC, confusion matrix
- **Interface:** Streamlit

The dataset is bundled with scikit-learn, so no separate CSV download is required. It is based on the Wisconsin Diagnostic Breast Cancer dataset.

## 2. Project structure

```text
CodeAlpha_DiseasePrediction/
├── app.py
├── model.py
├── requirements.txt
├── README.md
├── .gitignore
├── screenshots/
│   ├── dashboard.png
│   └── prediction.png
└── tests/
    └── test_model.py
```

## 3. Requirements

- Python 3.10 or newer
- pip
- Internet access for installing Python packages

## 4. Setup

Open a terminal in this project folder.

### Windows (PowerShell)

```powershell
py -3 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, use Command Prompt:

```bat
.venv\Scripts\activate.bat
```

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 5. Run the application

```bash
streamlit run app.py
```

Streamlit will print a local URL, usually `http://localhost:8501`. Open it in your browser.

Choose a classifier in the sidebar. The app trains the selected model, displays evaluation metrics and a confusion matrix, and lets you submit a set of 30 feature measurements for a demonstration prediction.

### Screenshots

#### Model performance & evaluation dashboard

![Streamlit Dashboard](screenshots/dashboard.png)

#### Sample prediction output

![Sample Prediction Output](screenshots/prediction.png)

## 6. Run tests

```bash
python -m pytest -v
```

The tests check dataset dimensions and labels, model training and metrics, and prediction output/probability consistency.

## 7. Dataset and target encoding

The dataset is loaded with:

```python
from sklearn.datasets import load_breast_cancer
```

Scikit-learn encodes the target as:

- `0` = malignant
- `1` = benign

The user interface translates these values into readable labels. The dataset contains 30 numeric measurements, including mean, standard error, and worst-value measurements for characteristics such as radius, texture, perimeter, area, and smoothness.

## 8. Machine-learning workflow

1. Load the dataset.
2. Separate input features and target labels.
3. Create a stratified 80/20 train-test split with a fixed random seed.
4. Scale features using `StandardScaler` within a Pipeline.
5. Train the selected classifier on the training data.
6. Predict the held-out test data.
7. Calculate classification metrics and the confusion matrix.
8. Use the trained pipeline to predict a submitted example.

The test set is held out from model fitting. The fixed random seed makes the split reproducible.

## 9. Metrics explained

- **Accuracy:** Fraction of all test predictions that are correct.
- **Precision:** Among samples predicted as benign, the fraction that are actually benign.
- **Recall:** Among actual benign samples, the fraction identified as benign.
- **F1-score:** Harmonic mean of precision and recall.
- **ROC-AUC:** Ranking performance across classification thresholds, using benign as the positive class.

For medical classification, metric choice and error costs require careful domain review. A high score on this small benchmark does not establish clinical safety or generalization to real patients.

## 10. GitHub upload

Create a repository named:

```text
CodeAlpha_DiseasePrediction
```

Then run:

```bash
git init
git add .
git commit -m "Add disease prediction machine learning project"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/CodeAlpha_DiseasePrediction.git
git push -u origin main
```

Replace `YOUR_USERNAME` with your GitHub username.

## 11. Suggested resume entry

**Disease Prediction from Medical Data | Python, Scikit-learn, Streamlit**

- Built a binary classification workflow using the Wisconsin Diagnostic Breast Cancer dataset (569 samples, 30 features).
- Trained and compared Random Forest and Logistic Regression models using a reproducible stratified train-test split and standardized preprocessing.
- Evaluated model performance using accuracy, precision, recall, F1-score, ROC-AUC, and a confusion matrix.
- Developed a Streamlit interface to explore model metrics and demonstrate predictions from input features.

Only add measured performance numbers to your resume after running the project and recording the results from your own execution.

## 12. Limitations and responsible use

- The dataset is small and is not representative of every population, clinic, device, or workflow.
- The model has not been clinically validated or externally tested.
- The input measurements are technical dataset features, not ordinary symptoms or self-measurements.
- Model probabilities are not personal medical-risk estimates.
- Do not enter real patient information into this demo.
- Do not use the output to make healthcare decisions.

## 13. Possible improvements

- Add cross-validation and hyperparameter tuning.
- Add ROC and precision-recall curves.
- Add feature-importance or model-explanation visualizations.
- Compare additional classifiers while keeping a separate final test set.
- Add automated linting and continuous integration.
