# Early Prediction of Students’ Academic Success and Dropout

MSC 520 – Artificial Intelligence | Fall 2026 | Fahad Bin Sultan University  
Student: Alwaleed Alshammari (202524020)  
Instructor: Mohammad A. Mezher

Repository: https://github.com/Alwaleeedd/MSC520-Student-Academic-Success

## Overview
This project compares Logistic Regression and XGBoost for three-class prediction (Dropout, Enrolled, Graduate). Scenario A uses 18 enrollment features; Scenario B adds six first-semester features. Second-semester and six timing-uncertain financial/economic features are excluded. The dataset contains 4,424 records. The stratified 80:20 split uses seed 42 (3,539 development and 885 test records). Five-fold stratified cross-validation selects hyperparameters by macro F1. Preprocessing is fitted inside each pipeline.

## Setup and execution
Use Python 3.12.7. The reported experiments used Windows and CPU computation. The system used a 12th Gen Intel Core i7-1255U and 15.83 GiB of system-reported RAM. Download the original dataset as described in `data/README.md`. From the repository root in Windows CMD:

```cmd
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
python -m pip check
python src\data_analysis.py
python src\preprocessing.py
python src\train_baseline.py
python src\train_xgboost.py
python src\evaluate.py
python src\advanced_analysis.py
```

Use the actual `requirements.txt` generated in the experimental environment. The deprecated Logistic Regression parameter C may emit a warning in the recorded scikit-learn version; it did not stop the reported runs.

## Test results
| Model | Scenario | Accuracy | Macro F1 | Macro AUROC |
|---|---|---:|---:|---:|
| Logistic Regression | A | 0.5288 | 0.4937 | 0.6949 |
| Logistic Regression | B | 0.7040 | 0.6611 | 0.8463 |
| XGBoost | A | 0.5785 | 0.4650 | 0.7058 |
| XGBoost | B | 0.7198 | 0.6190 | 0.8475 |

First-semester information improved both models. Logistic Regression B achieved the highest macro F1; XGBoost B achieved the highest accuracy. Class weighting differed between models, and these results do not establish statistically significant superiority. The fairness analysis is exploratory. This retrospective study is not a validated intervention system.

## Repository structure
- `src/`: six Python scripts, run in the order above.
- `data/README.md`: dataset provenance, license and access instructions.
- `results/`: aggregate metrics, cross-validation outputs and figures.
- `report/`: technical report in PDF.
- `slides/`: presentation in PPTX.
- `requirements.txt`: versions from the actual execution environment.

Row-level prediction and split files are generated locally. Avoid publicly sharing row-level student predictions or labels unnecessarily.

## References
- Realinho et al. (2021), Predict Students' Dropout and Academic Success, UCI Machine Learning Repository. https://doi.org/10.24432/C5MC89
- Realinho et al. (2022), Predicting Student Dropout and Academic Success. https://doi.org/10.3390/data7110146
- Chen and Guestrin (2016), XGBoost: A Scalable Tree Boosting System. https://doi.org/10.1145/2939672.2939785
- Pedregosa et al. (2011), Scikit-learn: Machine Learning in Python. https://jmlr.org/papers/v12/pedregosa11a.html

## AI Usage Declaration
Generative AI tools were used to support conceptual understanding, technical implementation, and document organization.
