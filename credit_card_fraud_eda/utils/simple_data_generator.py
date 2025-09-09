import pandas as pd
import numpy as np
import os

def generate_sample_data():
    """Generate simple sample data for testing"""
    np.random.seed(42)
    n_samples = 10000
    
    print(f"Generating {n_samples:,} sample transactions...")
    
    # Generate basic features
    data = {}
    
    # Time feature
    data['Time'] = np.sort(np.random.exponential(scale=1000, size=n_samples)).astype(int)
    
    # V1-V28 features (PCA-like)
    for i in range(1, 29):
        data[f'V{i}'] = np.random.normal(0, 1, n_samples)
    
    # Amount feature
    data['Amount'] = np.random.lognormal(mean=3, sigma=1.5, size=n_samples)
    data['Amount'] = np.clip(data['Amount'], 0, 25000)
    
    # Generate fraud labels (0.17% fraud rate)
    n_fraud = int(n_samples * 0.0017)
    fraud_indices = np.random.choice(n_samples, n_fraud, replace=False)
    data['Class'] = np.zeros(n_samples, dtype=int)
    data['Class'][fraud_indices] = 1
    
    # Modify some features for fraud cases to create patterns
    for idx in fraud_indices:
        data['V1'][idx] += np.random.normal(-2, 0.5)
        data['V2'][idx] += np.random.normal(2, 0.5)
        data['V14'][idx] += np.random.normal(-2.5, 0.5)
        data['V17'][idx] += np.random.normal(-1.8, 0.4)
        # Make fraud amounts generally smaller
        if np.random.random() < 0.7:
            data['Amount'][idx] = np.random.exponential(50)
    
    # Create DataFrame
    df = pd.DataFrame(data)
    
    # Reorder columns
    columns_order = ['Time'] + [f'V{i}' for i in range(1, 29)] + ['Amount', 'Class']
    df = df[columns_order]
    
    print(f"Sample data generated: {df.shape}")
    print(f"Fraud rate: {df['Class'].mean()*100:.4f}%")
    
    return df

if __name__ == "__main__":
    # Create data directory
    os.makedirs('../data', exist_ok=True)
    
    # Generate and save data
    df = generate_sample_data()
    df.to_csv('../data/sample_creditcard.csv', index=False)
    print("Sample data saved to ../data/sample_creditcard.csv")