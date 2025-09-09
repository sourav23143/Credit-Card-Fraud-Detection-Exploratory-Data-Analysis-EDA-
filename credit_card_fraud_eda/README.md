# Credit Card Fraud Detection - Exploratory Data Analysis

## Project Overview

This project performs comprehensive Exploratory Data Analysis (EDA) on credit card transactions to identify patterns and characteristics that can help detect fraudulent activities. The analysis is designed for the Banking/FinTech industry and follows professional data science practices.

## Objective

To analyze credit card transaction data and uncover patterns, trends, and anomalies that distinguish fraudulent transactions from legitimate ones, providing insights that can inform the development of fraud detection models.

## Dataset

- **Source**: Kaggle Credit Card Fraud Detection Dataset
- **Description**: Anonymized credit card transactions by European cardholders (September 2013)
- **Size**: 284,807 transactions with 31 features
- **Target**: Binary classification (0 = Normal, 1 = Fraud)

## Project Structure

```
credit_card_fraud_eda/
├── README.md
├── requirements.txt
├── notebooks/
│   └── fraud_detection_eda.ipynb
├── data/
│   └── (place creditcard.csv here)
├── visualizations/
│   └── (generated plots will be saved here)
└── reports/
    └── eda_summary.md
```

## Setup Instructions

1. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Download Dataset**:
   - Visit [Kaggle Credit Card Fraud Detection](https://www.kaggle.com/mlg-ulb/creditcardfraud)
   - Download `creditcard.csv` and place it in the `data/` folder

3. **Run Analysis**:
   - Open `notebooks/fraud_detection_eda.ipynb` in Jupyter Notebook or VS Code
   - Execute cells sequentially

## Key Features Analyzed

- **Time**: Time elapsed between transactions
- **V1-V28**: Anonymized features (PCA transformed)
- **Amount**: Transaction amount
- **Class**: Target variable (0=Normal, 1=Fraud)

## Tools & Technologies

- **Python 3.8+**
- **Pandas**: Data manipulation and analysis
- **NumPy**: Numerical computations
- **Matplotlib**: Basic plotting
- **Seaborn**: Statistical visualizations
- **Jupyter Notebook**: Interactive development environment

## Expected Outcomes

- Comprehensive understanding of transaction patterns
- Identification of fraud indicators
- Statistical insights about fraudulent vs normal transactions
- Visualizations highlighting key patterns
- Recommendations for fraud detection model development

## Author

Data Science Intern Project - Credit Card Fraud Detection EDA