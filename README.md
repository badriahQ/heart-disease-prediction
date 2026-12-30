# Heart Disease Prediction Using Machine Learning

Predicting whether a patient has cardiovascular disease from health and lifestyle data, by comparing three classification models: K-Nearest Neighbors, Logistic Regression, and Random Forest.

**Best model:** tuned Random Forest, with **73.1% accuracy** and a **ROC-AUC of 0.80** on 13,718 unseen records.

## Results

All models were tuned with 5-fold cross-validation and evaluated on the same test set.

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---|---|---|---|---|
| KNN (k = 21) | 0.7220 | 0.7314 | **0.6924** | 0.7113 | 0.7832 |
| Logistic Regression | 0.7260 | 0.7493 | 0.6704 | 0.7077 | 0.7910 |
| **Random Forest** | **0.7313** | **0.7537** | 0.6787 | **0.7142** | **0.7988** |

![ROC curves for the three models](roc_curves.png)

### Which features mattered most

Blood pressure accounted for about 64% of the Random Forest's feature importance, followed by age (14%) and cholesterol (9%).

![Random Forest feature importance](feature_importance.png)

## Dataset

[Cardiovascular Disease dataset](https://www.kaggle.com/datasets/sulianova/cardiovascular-disease-dataset) from Kaggle: 70,000 patient records with 11 input features, including age, blood pressure, cholesterol, glucose, smoking, and physical activity. The two classes are almost perfectly balanced.

## Approach

1. **Cleaning:** removed 24 duplicates and 1,390 records with impossible measurements, leaving 68,586 records.
2. **Split:** 80% training and 20% testing, stratified by the target.
3. **Preprocessing:** outlier clipping with a custom IQR transformer, scaling, and one-hot encoding. Everything runs inside a scikit-learn pipeline fitted on training data only, which prevents data leakage.
4. **Tuning:** `GridSearchCV` with 5-fold stratified cross-validation, scored by ROC-AUC.
5. **Evaluation:** accuracy, precision, recall, F1-score, ROC-AUC, and confusion matrices.

## Limitations

- The best model still missed 2,181 patients who had the disease (recall of 67.9%), so it is not suitable for diagnosis.
- The models were trained and tested on a single dataset.
- Performance was not checked separately by age group or gender.

## Files

| File | Contents |
|---|---|
| `heart_disease_prediction.ipynb` | Full code with outputs |
| `Heart_Disease_Prediction_Report.pdf` | Project report |

## How to run

1. Download `cardio_train.csv` from the Kaggle link above and place it next to the notebook.
2. Install the libraries: `pip install pandas numpy matplotlib seaborn scikit-learn jupyter`
3. Open `heart_disease_prediction.ipynb` and run all cells.

## About

Team project by four Data Science students at the University of Jeddah for the Applied Machine Learning course (CEDS-412).
