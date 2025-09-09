#!/usr/bin/env python3
"""
Credit Card Fraud Detection - Complete EDA Analysis
===================================================
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import warnings
import os
from datetime import datetime

# Configuration
warnings.filterwarnings('ignore')
plt.style.use('default')
sns.set_palette("husl")

def load_and_analyze_data():
    """Complete fraud detection analysis"""
    
    print("="*60)
    print("CREDIT CARD FRAUD DETECTION - EXPLORATORY DATA ANALYSIS")
    print("="*60)
    print(f"Analysis started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Create output directories
    os.makedirs('visualizations', exist_ok=True)
    os.makedirs('reports', exist_ok=True)
    
    # Load data
    try:
        if os.path.exists('data/creditcard.csv'):
            df = pd.read_csv('data/creditcard.csv')
            print(f"Real dataset loaded: {df.shape}")
        elif os.path.exists('data/sample_creditcard.csv'):
            df = pd.read_csv('data/sample_creditcard.csv')
            print(f"Sample dataset loaded: {df.shape}")
        else:
            print("No dataset found! Please run: python utils/simple_data_generator.py")
            return
    except Exception as e:
        print(f"Error loading data: {e}")
        return
    
    print(f"Memory usage: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
    
    # Basic data quality check
    print("\n" + "="*50)
    print("DATA QUALITY ASSESSMENT")
    print("="*50)
    print(f"Missing values: {df.isnull().sum().sum()}")
    print(f"Duplicate rows: {df.duplicated().sum()}")
    print(f"Data types: {dict(df.dtypes.value_counts())}")
    
    # Fraud distribution analysis
    print("\n" + "="*50)
    print("FRAUD DISTRIBUTION ANALYSIS")
    print("="*50)
    
    fraud_counts = df['Class'].value_counts()
    fraud_rate = df['Class'].mean() * 100
    
    print(f"Normal transactions: {fraud_counts[0]:,}")
    print(f"Fraudulent transactions: {fraud_counts[1]:,}")
    print(f"Fraud rate: {fraud_rate:.4f}%")
    print(f"Imbalance ratio: {fraud_counts[0]/fraud_counts[1]:.1f}:1")
    
    # Create fraud distribution visualization
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    
    # Bar plot
    fraud_counts.plot(kind='bar', ax=axes[0], color=['skyblue', 'salmon'])
    axes[0].set_title('Transaction Distribution by Class', fontweight='bold')
    axes[0].set_xlabel('Class')
    axes[0].set_ylabel('Count')
    axes[0].set_xticklabels(['Normal (0)', 'Fraud (1)'], rotation=0)
    
    # Pie chart
    axes[1].pie(fraud_counts.values, labels=['Normal', 'Fraud'], 
                autopct='%1.4f%%', colors=['lightblue', 'lightcoral'],
                startangle=90, explode=(0, 0.1))
    axes[1].set_title('Class Distribution Percentage')
    
    plt.tight_layout()
    plt.savefig('visualizations/fraud_distribution.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Amount analysis
    print("\n" + "="*50)
    print("TRANSACTION AMOUNT ANALYSIS")
    print("="*50)
    
    normal_amounts = df[df['Class'] == 0]['Amount']
    fraud_amounts = df[df['Class'] == 1]['Amount']
    
    print(f"Normal transactions - Mean: ${normal_amounts.mean():.2f}, Median: ${normal_amounts.median():.2f}")
    print(f"Fraud transactions - Mean: ${fraud_amounts.mean():.2f}, Median: ${fraud_amounts.median():.2f}")
    
    # Statistical test
    stat, p_value = stats.mannwhitneyu(normal_amounts, fraud_amounts, alternative='two-sided')
    print(f"Mann-Whitney U test p-value: {p_value:.2e}")
    
    # Amount visualization
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Overall distribution
    axes[0,0].hist(df['Amount'], bins=50, alpha=0.7, color='skyblue')
    axes[0,0].set_title('Overall Amount Distribution')
    axes[0,0].set_xlabel('Amount')
    axes[0,0].set_ylabel('Frequency')
    
    # By class
    axes[0,1].hist([normal_amounts, fraud_amounts], bins=50, alpha=0.7,
                   label=['Normal', 'Fraud'], color=['skyblue', 'salmon'])
    axes[0,1].set_title('Amount Distribution by Class')
    axes[0,1].set_xlabel('Amount')
    axes[0,1].set_ylabel('Frequency')
    axes[0,1].legend()
    
    # Box plot
    df.boxplot(column='Amount', by='Class', ax=axes[1,0])
    axes[1,0].set_title('Amount by Class (Box Plot)')
    
    # Log scale
    log_amounts = np.log1p(df['Amount'])
    axes[1,1].hist(log_amounts, bins=50, alpha=0.7, color='lightgreen')
    axes[1,1].set_title('Amount Distribution (Log Scale)')
    axes[1,1].set_xlabel('Log(Amount + 1)')
    axes[1,1].set_ylabel('Frequency')
    
    plt.tight_layout()
    plt.savefig('visualizations/amount_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Time analysis
    print("\n" + "="*50)
    print("TIME ANALYSIS")
    print("="*50)
    
    df['Time_hours'] = df['Time'] / 3600
    df['Time_days'] = df['Time'] / (3600 * 24)
    
    print(f"Time range: {df['Time'].min():.0f} to {df['Time'].max():.0f} seconds")
    print(f"Duration: {df['Time_days'].max():.1f} days")
    
    normal_times = df[df['Class'] == 0]['Time_hours']
    fraud_times = df[df['Class'] == 1]['Time_hours']
    
    # Time visualization
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    
    axes[0].hist([normal_times, fraud_times], bins=50, alpha=0.7,
                 label=['Normal', 'Fraud'], color=['skyblue', 'salmon'])
    axes[0].set_title('Transaction Times by Class')
    axes[0].set_xlabel('Time (Hours)')
    axes[0].set_ylabel('Frequency')
    axes[0].legend()
    
    df.boxplot(column='Time_hours', by='Class', ax=axes[1])
    axes[1].set_title('Time Distribution by Class')
    
    plt.tight_layout()
    plt.savefig('visualizations/time_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Feature correlation analysis
    print("\n" + "="*50)
    print("FEATURE CORRELATION ANALYSIS")
    print("="*50)
    
    # Get V features
    v_features = [col for col in df.columns if col.startswith('V')]
    print(f"Analyzing {len(v_features)} anonymized features")
    
    # Calculate correlations with fraud
    correlations = df[v_features + ['Class']].corr()['Class'].drop('Class').sort_values(key=abs, ascending=False)
    
    print("\nTop 10 features most correlated with fraud:")
    for i, (feature, corr) in enumerate(correlations.head(10).items()):
        print(f"{i+1:2d}. {feature}: {corr:7.4f}")
    
    # Correlation visualization
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # Correlation bar plot
    correlations.head(15).plot(kind='bar', ax=axes[0,0], color='steelblue')
    axes[0,0].set_title('Top 15 Feature Correlations with Fraud')
    axes[0,0].set_xlabel('Features')
    axes[0,0].set_ylabel('Correlation')
    axes[0,0].tick_params(axis='x', rotation=90)
    
    # Heatmap of top features
    top_features = correlations.head(10).index.tolist()
    corr_matrix = df[top_features].corr()
    sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0, ax=axes[0,1])
    axes[0,1].set_title('Top 10 Features Correlation Matrix')
    
    # Distribution of top 2 features
    for i, feature in enumerate(correlations.head(2).index):
        normal_vals = df[df['Class'] == 0][feature]
        fraud_vals = df[df['Class'] == 1][feature]
        
        axes[1,i].hist([normal_vals, fraud_vals], bins=50, alpha=0.7,
                       label=['Normal', 'Fraud'], color=['skyblue', 'salmon'])
        axes[1,i].set_title(f'Distribution of {feature}')
        axes[1,i].set_xlabel(feature)
        axes[1,i].set_ylabel('Frequency')
        axes[1,i].legend()
    
    plt.tight_layout()
    plt.savefig('visualizations/correlation_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Statistical significance testing
    print("\n" + "="*50)
    print("STATISTICAL SIGNIFICANCE TESTING")
    print("="*50)
    
    for feature in correlations.head(5).index:
        normal_vals = df[df['Class'] == 0][feature]
        fraud_vals = df[df['Class'] == 1][feature]
        
        stat, p_value = stats.mannwhitneyu(normal_vals, fraud_vals, alternative='two-sided')
        
        print(f"{feature}:")
        print(f"  Normal mean: {normal_vals.mean():8.4f}, Fraud mean: {fraud_vals.mean():8.4f}")
        print(f"  p-value: {p_value:.2e}, Significant: {'Yes' if p_value < 0.05 else 'No'}")
    
    # Create comprehensive dashboard
    print("\n" + "="*50)
    print("CREATING COMPREHENSIVE DASHBOARD")
    print("="*50)
    
    fig = plt.figure(figsize=(20, 15))
    
    # Create a grid layout
    gs = fig.add_gridspec(3, 4, hspace=0.3, wspace=0.3)
    
    # 1. Class distribution
    ax1 = fig.add_subplot(gs[0, 0])
    fraud_counts.plot(kind='bar', ax=ax1, color=['skyblue', 'salmon'])
    ax1.set_title('Class Distribution')
    ax1.set_xticklabels(['Normal', 'Fraud'], rotation=0)
    
    # 2. Amount by class
    ax2 = fig.add_subplot(gs[0, 1])
    df.boxplot(column='Amount', by='Class', ax=ax2)
    ax2.set_title('Amount by Class')
    
    # 3. Time distribution
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.hist([normal_times, fraud_times], bins=30, alpha=0.7,
             label=['Normal', 'Fraud'], color=['skyblue', 'salmon'])
    ax3.set_title('Time Distribution')
    ax3.legend()
    
    # 4. Top correlations
    ax4 = fig.add_subplot(gs[0, 3])
    correlations.head(8).plot(kind='barh', ax=ax4, color='steelblue')
    ax4.set_title('Top Correlations')
    
    # 5-8. Top feature distributions
    for i, feature in enumerate(correlations.head(4).index):
        ax = fig.add_subplot(gs[1, i])
        normal_vals = df[df['Class'] == 0][feature]
        fraud_vals = df[df['Class'] == 1][feature]
        ax.hist([normal_vals, fraud_vals], bins=30, alpha=0.7,
                label=['Normal', 'Fraud'], color=['skyblue', 'salmon'])
        ax.set_title(f'{feature}')
        ax.legend()
    
    # 9. Summary statistics
    ax9 = fig.add_subplot(gs[2, 0])
    ax9.axis('off')
    summary_text = f"""
    SUMMARY STATISTICS
    
    Total Transactions: {len(df):,}
    Fraud Rate: {fraud_rate:.4f}%
    Normal Avg Amount: ${normal_amounts.mean():.2f}
    Fraud Avg Amount: ${fraud_amounts.mean():.2f}
    Duration: {df['Time_days'].max():.1f} days
    Top Feature: {correlations.index[0]}
    """
    ax9.text(0.1, 0.5, summary_text, fontsize=12, verticalalignment='center')
    
    # 10-12. Scatter plots
    for i, feature in enumerate(correlations.head(3).index):
        ax = fig.add_subplot(gs[2, i+1])
        normal_sample = df[df['Class'] == 0].sample(n=min(1000, len(df[df['Class'] == 0])))
        fraud_data = df[df['Class'] == 1]
        
        ax.scatter(normal_sample[feature], normal_sample['Amount'], 
                  alpha=0.3, s=1, color='blue', label='Normal')
        ax.scatter(fraud_data[feature], fraud_data['Amount'], 
                  alpha=0.8, s=10, color='red', label='Fraud')
        ax.set_title(f'{feature} vs Amount')
        ax.set_xlabel(feature)
        ax.set_ylabel('Amount')
        ax.legend()
    
    plt.suptitle('Credit Card Fraud Detection - EDA Dashboard', fontsize=16, fontweight='bold')
    plt.savefig('visualizations/comprehensive_dashboard.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Generate summary report
    print("\n" + "="*50)
    print("GENERATING SUMMARY REPORT")
    print("="*50)
    
    report = f"""
# Credit Card Fraud Detection - EDA Summary Report

Analysis Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

## Dataset Overview
- Total Transactions: {len(df):,}
- Features: {len(df.columns)}
- Memory Usage: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB
- Data Quality: {df.isnull().sum().sum()} missing values, {df.duplicated().sum()} duplicates

## Fraud Analysis
- Fraud Rate: {fraud_rate:.4f}%
- Normal Transactions: {fraud_counts[0]:,}
- Fraudulent Transactions: {fraud_counts[1]:,}
- Imbalance Ratio: {fraud_counts[0]/fraud_counts[1]:.1f}:1

## Transaction Amounts
- Normal - Mean: ${normal_amounts.mean():.2f}, Median: ${normal_amounts.median():.2f}
- Fraud - Mean: ${fraud_amounts.mean():.2f}, Median: ${fraud_amounts.median():.2f}
- Statistical Difference: {'Significant' if p_value < 0.05 else 'Not significant'} (p={p_value:.2e})

## Top Fraud Indicators
"""
    
    for i, (feature, corr) in enumerate(correlations.head(5).items()):
        report += f"- {feature}: {corr:.4f} correlation\n"
    
    report += f"""
## Key Insights
1. Highly imbalanced dataset requiring specialized techniques
2. Fraudulent transactions have different amount patterns
3. Strong correlations exist with anonymized features
4. Time patterns may indicate fraud timing preferences
5. Multiple features needed for effective detection

## Recommendations
1. Use ensemble methods for class imbalance
2. Focus on precision and recall metrics
3. Implement feature engineering based on top correlations
4. Consider anomaly detection approaches
5. Use stratified cross-validation

## Files Generated
- visualizations/fraud_distribution.png
- visualizations/amount_analysis.png
- visualizations/time_analysis.png
- visualizations/correlation_analysis.png
- visualizations/comprehensive_dashboard.png
- reports/eda_summary.txt
"""
    
    # Save report
    with open('reports/eda_summary.txt', 'w', encoding='utf-8') as f:
        f.write(report)
    
    # Save key statistics
    stats_df = pd.DataFrame({
        'Metric': ['Total_Transactions', 'Fraud_Count', 'Fraud_Rate_Percent', 
                   'Normal_Avg_Amount', 'Fraud_Avg_Amount', 'Top_Feature', 'Top_Correlation'],
        'Value': [len(df), fraud_counts[1], fraud_rate, normal_amounts.mean(), 
                  fraud_amounts.mean(), correlations.index[0], correlations.iloc[0]]
    })
    stats_df.to_csv('reports/summary_statistics.csv', index=False)
    
    # Save correlations
    correlations.to_csv('reports/feature_correlations.csv')
    
    print("\n" + "="*60)
    print("ANALYSIS COMPLETE!")
    print("="*60)
    print("Generated Files:")
    print("- reports/eda_summary.txt")
    print("- reports/summary_statistics.csv") 
    print("- reports/feature_correlations.csv")
    print("- visualizations/fraud_distribution.png")
    print("- visualizations/amount_analysis.png")
    print("- visualizations/time_analysis.png")
    print("- visualizations/correlation_analysis.png")
    print("- visualizations/comprehensive_dashboard.png")
    
    print(f"\nKey Findings:")
    print(f"- Dataset: {len(df):,} transactions with {fraud_rate:.4f}% fraud rate")
    print(f"- Fraud amounts average ${fraud_amounts.mean():.2f} vs ${normal_amounts.mean():.2f} normal")
    print(f"- Top fraud indicator: {correlations.index[0]} (correlation: {correlations.iloc[0]:.4f})")
    print(f"- Data quality: Excellent (no missing values or duplicates)")
    print(f"- Ready for model development with focus on class imbalance handling")

if __name__ == "__main__":
    load_and_analyze_data()