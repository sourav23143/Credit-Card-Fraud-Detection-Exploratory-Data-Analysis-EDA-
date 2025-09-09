#!/usr/bin/env python3
"""
Sample Credit Card Data Generator
=================================

This script generates a sample dataset that mimics the structure of the 
Kaggle Credit Card Fraud Detection dataset for testing purposes.

Note: This is for demonstration only. For actual analysis, please use 
the real dataset from Kaggle.
"""

import pandas as pd
import numpy as np
from datetime import datetime
import os

def generate_sample_data(n_samples=10000, fraud_rate=0.0017, random_state=42):
    """
    Generate sample credit card transaction data
    
    Parameters:
    -----------
    n_samples : int
        Number of transactions to generate
    fraud_rate : float
        Proportion of fraudulent transactions
    random_state : int
        Random seed for reproducibility
    """
    np.random.seed(random_state)
    
    print(f"🔄 Generating {n_samples:,} sample transactions...")
    
    # Generate basic structure
    data = {}
    
    # Time feature (seconds from start)
    data['Time'] = np.sort(np.random.exponential(scale=1000, size=n_samples))
    data['Time'] = (data['Time'] - data['Time'].min()).astype(int)
    
    # Generate V1-V28 features (PCA-like transformed features)
    for i in range(1, 29):
        # Normal distribution with some skewness
        data[f'V{i}'] = np.random.normal(0, 1, n_samples)
        if i % 3 == 0:  # Add some skewness to certain features
            data[f'V{i}'] = np.random.exponential(1, n_samples) - 1
    
    # Amount feature
    # Most transactions are small amounts, some larger ones
    amounts = np.random.lognormal(mean=3, sigma=1.5, size=n_samples)
    amounts = np.clip(amounts, 0, 25000)  # Cap at reasonable maximum
    data['Amount'] = amounts
    
    # Generate fraud labels
    n_fraud = int(n_samples * fraud_rate)
    fraud_indices = np.random.choice(n_samples, n_fraud, replace=False)
    data['Class'] = np.zeros(n_samples, dtype=int)
    data['Class'][fraud_indices] = 1
    
    # Modify features for fraud cases to create patterns
    for idx in fraud_indices:
        # Fraudulent transactions tend to have different patterns
        # Modify some V features
        data['V1'][idx] += np.random.normal(-2, 0.5)
        data['V2'][idx] += np.random.normal(2, 0.5)
        data['V3'][idx] += np.random.normal(-1, 0.3)
        data['V4'][idx] += np.random.normal(1.5, 0.4)
        data['V11'][idx] += np.random.normal(-1.5, 0.3)
        data['V12'][idx] += np.random.normal(1.2, 0.3)
        data['V14'][idx] += np.random.normal(-2.5, 0.5)
        data['V17'][idx] += np.random.normal(-1.8, 0.4)
        
        # Fraudulent amounts tend to be smaller on average
        if np.random.random() < 0.7:  # 70% of fraud transactions
            data['Amount'][idx] = np.random.exponential(50)
    
    # Create DataFrame
    df = pd.DataFrame(data)
    
    # Reorder columns to match original dataset
    columns_order = ['Time'] + [f'V{i}' for i in range(1, 29)] + ['Amount', 'Class']
    df = df[columns_order]
    
    print(f"✅ Sample data generated successfully!")
    print(f"📊 Shape: {df.shape}")
    print(f"🎯 Fraud rate: {df['Class'].mean()*100:.4f}%")
    print(f"💰 Amount range: ${df['Amount'].min():.2f} - ${df['Amount'].max():.2f}")
    
    return df

def save_sample_data(df, filepath='../data/sample_creditcard.csv'):
    """Save the generated sample data"""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    df.to_csv(filepath, index=False)
    print(f"💾 Sample data saved to: {filepath}")
    return filepath

def create_data_info():
    """Create information file about the sample data"""
    info_content = """
# Sample Credit Card Data Information

## ⚠️ IMPORTANT NOTICE
This is **SAMPLE DATA** generated for demonstration purposes only. 
For actual fraud detection analysis, please use the real dataset from Kaggle:
https://www.kaggle.com/mlg-ulb/creditcardfraud

## Dataset Structure
- **Time**: Seconds elapsed between transactions
- **V1-V28**: Anonymized features (simulated PCA components)
- **Amount**: Transaction amount in currency units
- **Class**: Target variable (0 = Normal, 1 = Fraud)

## Sample Data Characteristics
- Mimics the structure of the real dataset
- Contains realistic fraud patterns
- Maintains similar statistical properties
- Suitable for testing code and methodology

## Usage
This sample data can be used to:
- Test the EDA pipeline
- Validate analysis code
- Demonstrate visualization techniques
- Practice fraud detection methods

## Limitations
- Not based on real transaction data
- Patterns are artificially created
- Should not be used for production models
- Results may not reflect real-world performance

## Next Steps
1. Test your analysis with this sample data
2. Download the real dataset from Kaggle
3. Replace sample data with real data
4. Run complete analysis on actual data
"""
    
    with open('../data/SAMPLE_DATA_INFO.md', 'w') as f:
        f.write(info_content)
    
    print("📝 Sample data information saved to ../data/SAMPLE_DATA_INFO.md")

def main():
    """Generate sample data for testing"""
    print("🎲 Credit Card Sample Data Generator")
    print("="*50)
    
    # Generate sample data
    df = generate_sample_data(n_samples=10000, fraud_rate=0.0017)
    
    # Save the data
    filepath = save_sample_data(df)
    
    # Create info file
    create_data_info()
    
    print("\n✅ Sample data generation complete!")
    print(f"📁 Files created:")
    print(f"   • {filepath}")
    print(f"   • ../data/SAMPLE_DATA_INFO.md")
    print("\n🔄 You can now test the EDA pipeline with this sample data")
    print("💡 Remember to replace with real Kaggle data for actual analysis")

if __name__ == "__main__":
    main()