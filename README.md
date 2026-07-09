# bagging_boosting_water_purity
# Water Purity Classification using Ensemble Methods (Bagging & Boosting)

This repository contains a Google Colab notebook (`2317422_water_purity.ipynb`) dedicated to evaluating and classifying water quality metrics using advanced machine learning ensemble techniques, specifically focusing on **AdaBoost (Boosting)** and **Random Forest (Bagging)**.

---

## 📌 Business Problem

Access to clean, safe drinking water is a fundamental human requirement and a critical public health objective. Manually assessing water safety through traditional lab cultures and expansive testing is time-consuming, expensive, and difficult to scale in real-time. 

### Objective
The objective of this project is to build an automated, highly reliable predictive model capable of classifying water purity instantly based on physiological and chemical properties:
*   **PH**: Potential of Hydrogen (acidic/alkaline levels).
*   **TDS**: Total Dissolved Solids.
*   **NTU**: Nephelometric Turbidity Units (water clarity/cloudiness).
*   **TEMP**: Water Temperature.
*   **TU**: Turbidity Units.

By instantly analyzing these indicators, municipal water treatment systems, environmental agencies, and automated sensors can immediately flags dangerous water quality levels, ensuring rapid safety interventions.

---

## ⚙️ Process and Methodology

The project follows a structured data science workflow to move from raw data to production-ready ensemble classifiers:

### 1. Data Loading & Exploratory Data Analysis (EDA)
*   **Multi-Scenario Data**: The project loads two datasets: a binary classification dataset (`dataset1`) and a multi-class dataset (`dataset2`) to understand different formatting structures.
*   **Imbalance Inspection**: Evaluated the class distributions of both datasets:
    *   *Dataset 1 (Binary)*: Heavily skewed (~85.85% Class 0 vs. ~14.15% Class 1).
    *   *Dataset 2 (Multi-Class)*: Highly uneven split (~63.22% Class 2, ~22.64% Class 0, and ~14.15% Class 1).
*   **Strategic Recommendations**: Documented core techniques for mitigating class imbalance, such as **SMOTE (Synthetic Minority Over-sampling Technique)**, class-weight balancing, and cost-sensitive loss adjustments.

### 2. Data Preprocessing & Pipeline Construction
*   **Feature-Target Isolation**: Segregated the target variable (`TARGET`) from the physical water attributes ($X$).
*   **Stratified Data Splitting**: Implemented a 70/30 train-test split using `stratify=y` to preserve the precise class proportions across both training and evaluation subsets.
*   **Data Imputation**: Resolved structural flaws (`NaN` values causing model failures) by introducing `SimpleImputer` using a mean-value strategy fitted exclusively on the training partition.

### 3. Model Training & Evaluation
Two robust ensemble architectures were trained and structurally timed:
*   **Boosting (AdaBoost Classifier)**: Configured with 100 `DecisionTreeClassifier` base estimators (stumps) with a `max_depth=1` to focus sequentially on hard-to-classify samples.
*   **Bagging (Random Forest Classifier)**: Configured with 100 parallel Decision Trees to reduce model variance through voting aggregates.

---

## 📊 Results and Performance Metrics

Both models achieved exceptional performance on the multi-class dataset (`dataset2`), demonstrating that the chemical and physical attributes captured in the data are incredibly strong predictors of water quality categories.

<img width="789" height="490" alt="image" src="https://github.com/user-attachments/assets/a8d96784-133b-4d44-9d8d-9d49c511f210" />
<img width="1790" height="590" alt="image" src="https://github.com/user-attachments/assets/845346f6-3c1e-444b-9e45-a9558d8b8e49" />



### Model Performance Comparison

| Metric | AdaBoost Classifier | Random Forest Classifier |
| :--- | :--- | :--- |
| **Accuracy** | **99.76%** | 99.64% |
| **Precision (Weighted)** | **99.77%** | 99.65% |
| **F1-Score (Weighted)** | **99.76%** | 99.64% |
| **Training Time** | **0.7688 seconds** | 0.7879 seconds |

### Key Takeaways
1.  **Top Performer**: **AdaBoost** slightly outperformed Random Forest across all core metrics, yielding an elite F1-Score of **99.76%**.
2.  **Efficiency**: Both algorithms proved highly computationally efficient, finalizing training on nearly 2,000 samples in **under 0.8 seconds**. 
3.  **Business Viability**: The near-perfect precision and recall indicators mean that the risk of false negatives (mistakenly classifying dangerous water as clean) is drastically minimized, making either model highly viable for real-world automated screening systems.

---

## 🛠️ How to Run this Notebook

1. Clone this repository or download the `.ipynb` file.
2. Upload the notebook to [Google Colab](https://colab.research.google.com/).
3. Ensure your Google Drive is mounted and change the file paths to point to your respective `observation -binaryclass.csv` and `observation -multiclass.csv` datasets:
   ```python
   dataset2 = pd.read_csv('/path_to_your_data/observation -multiclass.csv')
