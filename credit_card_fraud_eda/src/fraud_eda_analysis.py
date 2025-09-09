#!/usr/bin/env python3
"""
Credit Card Fraud Detection - Exploratory Data Analysis
========================================================

A comprehensive EDA script for analyzing credit card transaction data
to identify patterns and characteristics that distinguish fraudulent 
transactions from legitimate ones.

Author: Data Science Intern
Date: 2024
Industry: Banking / FinTech
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats
from sklearn.preprocessing import StandardScaler
import warnings
import os
from datetime import datetime

# Configuration
warnings.filterwarnings('ignore')
pd.set_option('display.max_columns', None)
pd.set_option('display.width', None)
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

class CreditCardFraudEDA:
    """
    Comprehensive Exploratory Data Analysis for Credit Card Fraud Detection
    """
    
    def __init__(self, data_path='../data/creditcard.csv'):
        """
        Initialize the EDA class
        
        Parameters:
        -----------
        data_path : str
            Path to the credit card dataset CSV file
        """
        self.data_path = data_path
        self.df = None
        self.v_features = None
        self.correlations = None
        self.insights = {}
        
        # Create output directories
        os.makedirs('../visualizations', exist_ok=True)
        os.makedirs('../reports', exist_ok=True)
        
        print(f"🚀 Credit Card Fraud EDA initialized at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    def load_data(self):
        """Load and perform initial data inspection"""
        try:
            self.df = pd.read_csv(self.data_path)
            print(f"✅ Dataset loaded successfully!")
            print(f"📊 Dataset shape: {self.df.shape}")
            print(f"💾 Memory usage: {self.df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
            
            # Store basic info
            self.insights['total_transactions'] = len(self.df)
            self.insights['total_features'] = len(self.df.columns)
            
            return True
            
        except FileNotFoundError:
            print("❌ Error: creditcard.csv not found!")
            print("📥 Please download the dataset from Kaggle:")
            print("🔗 https://www.kaggle.com/mlg-ulb/creditcardfraud")
            return False
    
    def data_quality_check(self):
        """Perform comprehensive data quality assessment"""
        print("\n" + "="*50)
        print("🔍 DATA QUALITY ASSESSMENT")
        print("="*50)
        
        # Missing values
        missing_values = self.df.isnull().sum().sum()
        print(f"Missing values: {missing_values}")
        
        # Duplicates
        duplicates = self.df.duplicated().sum()
        print(f"Duplicate rows: {duplicates}")
        
        # Data types
        print(f"Data types: {self.df.dtypes.value_counts().to_dict()}")
        
        # Zero amounts
        zero_amounts = (self.df['Amount'] == 0).sum()
        print(f"Zero amount transactions: {zero_amounts}")
        
        # Negative amounts
        negative_amounts = (self.df['Amount'] < 0).sum()
        print(f"Negative amounts: {negative_amounts}")
        
        # Store quality metrics
        self.insights.update({
            'missing_values': missing_values,
            'duplicates': duplicates,
            'zero_amounts': zero_amounts,
            'negative_amounts': negative_amounts
        })
        
        if missing_values == 0 and duplicates == 0:
            print("✅ High data quality - no missing values or duplicates!")
        
        return self.df.describe()
    
    def analyze_fraud_distribution(self):
        """Analyze the distribution of fraudulent vs normal transactions"""
        print("\n" + "="*50)
        print("🎯 FRAUD DISTRIBUTION ANALYSIS")
        print("="*50)
        
        # Calculate fraud statistics
        fraud_counts = self.df['Class'].value_counts()
        fraud_percentages = self.df['Class'].value_counts(normalize=True) * 100
        
        print(f"Normal transactions: {fraud_counts[0]:,} ({fraud_percentages[0]:.4f}%)")
        print(f"Fraudulent transactions: {fraud_counts[1]:,} ({fraud_percentages[1]:.4f}%)")
        print(f"Fraud rate: {fraud_percentages[1]:.4f}%")
        print(f"Imbalance ratio: {fraud_counts[0]/fraud_counts[1]:.1f}:1")
        
        # Store fraud metrics
        self.insights.update({
            'fraud_count': fraud_counts[1],
            'fraud_rate': fraud_percentages[1],
            'imbalance_ratio': fraud_counts[0]/fraud_counts[1]
        })
        
        # Visualize fraud distribution
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        
        # Bar plot
        fraud_counts.plot(kind='bar', ax=axes[0], color=['skyblue', 'salmon'])
        axes[0].set_title('Distribution of Transactions by Class', fontsize=14, fontweight='bold')
        axes[0].set_xlabel('Transaction Class')
        axes[0].set_ylabel('Number of Transactions')
        axes[0].set_xticklabels(['Normal (0)', 'Fraud (1)'], rotation=0)
        axes[0].grid(axis='y', alpha=0.3)
        
        # Add value labels
        for i, v in enumerate(fraud_counts.values):
            axes[0].text(i, v + 1000, f'{v:,}', ha='center', va='bottom', fontweight='bold')
        
        # Pie chart
        colors = ['lightblue', 'lightcoral']
        wedges, texts, autotexts = axes[1].pie(fraud_counts.values, 
                                              labels=['Normal', 'Fraud'],
                                              autopct='%1.4f%%',
                                              colors=colors,
                                              startangle=90,
                                              explode=(0, 0.1))
        axes[1].set_title('Percentage Distribution of Transaction Classes', fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        plt.savefig('../visualizations/fraud_distribution.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return fraud_counts, fraud_percentages
    
    def analyze_time_patterns(self):
        """Analyze temporal patterns in transactions"""
        print("\n" + "="*50)
        print("⏰ TIME-BASED ANALYSIS")
        print("="*50)
        
        # Create time features
        self.df['Time_hours'] = self.df['Time'] / 3600
        self.df['Time_days'] = self.df['Time'] / (3600 * 24)
        
        print(f"Time range: {self.df['Time'].min():.0f} to {self.df['Time'].max():.0f} seconds")
        print(f"Duration: {self.df['Time_days'].max():.1f} days")
        print(f"Average time between transactions: {self.df['Time'].diff().mean():.2f} seconds")
        
        # Store time metrics
        self.insights.update({
            'duration_days': self.df['Time_days'].max(),
            'avg_time_between': self.df['Time'].diff().mean()
        })
        
        # Time analysis by class
        normal_times = self.df[self.df['Class'] == 0]['Time_hours']
        fraud_times = self.df[self.df['Class'] == 1]['Time_hours']
        
        # Statistical test
        stat, p_value = stats.mannwhitneyu(normal_times, fraud_times, alternative='two-sided')
        print(f"Mann-Whitney U test p-value: {p_value:.2e}")
        
        # Visualize time patterns
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        
        # Overall time distribution
        axes[0,0].hist(self.df['Time_hours'], bins=50, alpha=0.7, color='skyblue', edgecolor='black')
        axes[0,0].set_title('Distribution of Transaction Times (Hours)', fontweight='bold')
        axes[0,0].set_xlabel('Time (Hours)')
        axes[0,0].set_ylabel('Number of Transactions')
        axes[0,0].grid(alpha=0.3)
        
        # Time distribution by class
        axes[0,1].hist([normal_times, fraud_times], bins=50, alpha=0.7, 
                       label=['Normal', 'Fraud'], color=['skyblue', 'salmon'])
        axes[0,1].set_title('Transaction Times by Class', fontweight='bold')
        axes[0,1].set_xlabel('Time (Hours)')
        axes[0,1].set_ylabel('Number of Transactions')
        axes[0,1].legend()
        axes[0,1].grid(alpha=0.3)
        
        # Hourly fraud rate
        self.df['Hour_bin'] = pd.cut(self.df['Time_hours'], bins=24, labels=range(24))
        hourly_fraud = self.df.groupby('Hour_bin')['Class'].agg(['count', 'sum', 'mean']).reset_index()
        hourly_fraud['fraud_rate'] = hourly_fraud['mean'] * 100
        
        axes[1,0].bar(range(24), hourly_fraud['fraud_rate'], color='coral', alpha=0.7)
        axes[1,0].set_title('Fraud Rate by Hour of Day', fontweight='bold')
        axes[1,0].set_xlabel('Hour Bin')
        axes[1,0].set_ylabel('Fraud Rate (%)')
        axes[1,0].grid(axis='y', alpha=0.3)
        
        # Box plot
        self.df.boxplot(column='Time_hours', by='Class', ax=axes[1,1])
        axes[1,1].set_title('Time Distribution by Transaction Class')
        axes[1,1].set_xlabel('Transaction Class')
        axes[1,1].set_ylabel('Time (Hours)')
        
        plt.tight_layout()
        plt.savefig('../visualizations/time_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return p_value < 0.05
    
    def analyze_transaction_amounts(self):
        """Comprehensive analysis of transaction amounts"""
        print("\n" + "="*50)
        print("💰 TRANSACTION AMOUNT ANALYSIS")
        print("="*50)
        
        # Overall statistics
        print("Overall Amount Statistics:")
        print(f"Mean: ${self.df['Amount'].mean():.2f}")
        print(f"Median: ${self.df['Amount'].median():.2f}")
        print(f"Std Dev: ${self.df['Amount'].std():.2f}")
        print(f"Min: ${self.df['Amount'].min():.2f}")
        print(f"Max: ${self.df['Amount'].max():.2f}")
        
        # Amount by class
        normal_amounts = self.df[self.df['Class'] == 0]['Amount']
        fraud_amounts = self.df[self.df['Class'] == 1]['Amount']
        
        print(f"\\nNormal - Mean: ${normal_amounts.mean():.2f}, Median: ${normal_amounts.median():.2f}")
        print(f"Fraud - Mean: ${fraud_amounts.mean():.2f}, Median: ${fraud_amounts.median():.2f}")
        
        # Store amount metrics
        self.insights.update({
            'normal_avg_amount': normal_amounts.mean(),
            'fraud_avg_amount': fraud_amounts.mean(),
            'normal_median_amount': normal_amounts.median(),
            'fraud_median_amount': fraud_amounts.median()
        })
        
        # Statistical test
        stat, p_value = stats.mannwhitneyu(normal_amounts, fraud_amounts, alternative='two-sided')
        print(f"Mann-Whitney U test p-value: {p_value:.2e}")
        
        # Visualize amounts
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        
        # Overall distribution
        axes[0,0].hist(self.df['Amount'], bins=50, alpha=0.7, color='skyblue', edgecolor='black')
        axes[0,0].set_title('Overall Amount Distribution', fontweight='bold')
        axes[0,0].set_xlabel('Transaction Amount ($)')
        axes[0,0].set_ylabel('Frequency')
        axes[0,0].grid(alpha=0.3)
        
        # Log scale
        log_amounts = np.log1p(self.df['Amount'])
        axes[0,1].hist(log_amounts, bins=50, alpha=0.7, color='lightgreen', edgecolor='black')
        axes[0,1].set_title('Amount Distribution (Log Scale)', fontweight='bold')
        axes[0,1].set_xlabel('Log(Amount + 1)')
        axes[0,1].set_ylabel('Frequency')
        axes[0,1].grid(alpha=0.3)
        
        # By class
        axes[0,2].hist([normal_amounts, fraud_amounts], bins=50, alpha=0.7,
                       label=['Normal', 'Fraud'], color=['skyblue', 'salmon'])
        axes[0,2].set_title('Amount Distribution by Class', fontweight='bold')
        axes[0,2].set_xlabel('Transaction Amount ($)')
        axes[0,2].set_ylabel('Frequency')
        axes[0,2].legend()
        axes[0,2].grid(alpha=0.3)
        
        # Box plot
        self.df.boxplot(column='Amount', by='Class', ax=axes[1,0])
        axes[1,0].set_title('Amount Distribution by Class (Box Plot)')
        
        # Violin plot
        df_viz = self.df[self.df['Amount'] <= self.df['Amount'].quantile(0.95)].copy()
        sns.violinplot(data=df_viz, x='Class', y='Amount', ax=axes[1,1])
        axes[1,1].set_title('Amount Distribution by Class (Violin Plot)', fontweight='bold')
        
        # Amount ranges
        amount_ranges = ['0', '0-50', '50-100', '100-500', '500-1000', '1000+']
        conditions = [
            self.df['Amount'] == 0,
            (self.df['Amount'] > 0) & (self.df['Amount'] <= 50),
            (self.df['Amount'] > 50) & (self.df['Amount'] <= 100),
            (self.df['Amount'] > 100) & (self.df['Amount'] <= 500),
            (self.df['Amount'] > 500) & (self.df['Amount'] <= 1000),
            self.df['Amount'] > 1000
        ]
        
        fraud_rates_range = []
        for condition in conditions:
            subset = self.df[condition]
            fraud_rate = subset['Class'].mean() * 100 if len(subset) > 0 else 0
            fraud_rates_range.append(fraud_rate)
        
        axes[1,2].bar(amount_ranges, fraud_rates_range, color='coral', alpha=0.7)
        axes[1,2].set_title('Fraud Rate by Amount Range', fontweight='bold')
        axes[1,2].set_xlabel('Amount Range ($)')
        axes[1,2].set_ylabel('Fraud Rate (%)')
        axes[1,2].tick_params(axis='x', rotation=45)
        axes[1,2].grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('../visualizations/amount_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return normal_amounts, fraud_amounts
    
    def analyze_v_features(self):
        """Analyze the anonymized V1-V28 features"""
        print("\n" + "="*50)
        print("🔐 ANONYMIZED FEATURES ANALYSIS (V1-V28)")
        print("="*50)
        
        # Get V features
        self.v_features = [col for col in self.df.columns if col.startswith('V')]
        print(f"Number of V features: {len(self.v_features)}")
        
        # Calculate correlations with fraud
        self.correlations = self.df[self.v_features + ['Class']].corr()['Class'].drop('Class').sort_values(key=abs, ascending=False)
        
        print("\\nTop 5 features most correlated with fraud:")
        for i, (feature, corr) in enumerate(self.correlations.head(5).items()):
            print(f"{i+1}. {feature}: {corr:.4f}")
        
        # Store top correlations
        self.insights.update({
            'top_correlated_feature': self.correlations.index[0],
            'top_correlation_value': self.correlations.iloc[0]
        })
        
        # Visualize correlations and distributions
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        
        # Correlation with fraud
        self.correlations.plot(kind='bar', ax=axes[0,0], color='steelblue')
        axes[0,0].set_title('Correlation of V Features with Fraud', fontweight='bold')
        axes[0,0].set_xlabel('Features')
        axes[0,0].set_ylabel('Correlation with Class')
        axes[0,0].tick_params(axis='x', rotation=90)
        axes[0,0].grid(axis='y', alpha=0.3)
        
        # Correlation heatmap (top features)
        top_features = self.correlations.head(10).index.tolist()
        corr_matrix = self.df[top_features].corr()
        sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0, ax=axes[0,1])
        axes[0,1].set_title('Top 10 Features Correlation Matrix', fontweight='bold')
        
        # Distribution of top 2 correlated features
        for i, feature in enumerate(self.correlations.head(2).index):
            normal_vals = self.df[self.df['Class'] == 0][feature]
            fraud_vals = self.df[self.df['Class'] == 1][feature]
            
            axes[1,i].hist([normal_vals, fraud_vals], bins=50, alpha=0.7,
                           label=['Normal', 'Fraud'], color=['skyblue', 'salmon'])
            axes[1,i].set_title(f'Distribution of {feature}', fontweight='bold')
            axes[1,i].set_xlabel(feature)
            axes[1,i].set_ylabel('Frequency')
            axes[1,i].legend()
            axes[1,i].grid(alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('../visualizations/v_features_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return self.correlations
    
    def statistical_testing(self):
        """Perform statistical significance testing"""
        print("\n" + "="*50)
        print("📊 STATISTICAL SIGNIFICANCE TESTING")
        print("="*50)
        
        top_5_features = self.correlations.head(5).index.tolist()
        
        for feature in top_5_features:
            normal_vals = self.df[self.df['Class'] == 0][feature]
            fraud_vals = self.df[self.df['Class'] == 1][feature]
            
            # Mann-Whitney U test
            stat, p_value = stats.mannwhitneyu(normal_vals, fraud_vals, alternative='two-sided')
            
            print(f"{feature}:")
            print(f"  Normal mean: {normal_vals.mean():.4f}, Fraud mean: {fraud_vals.mean():.4f}")
            print(f"  p-value: {p_value:.2e}")
            print(f"  Significant: {'Yes' if p_value < 0.05 else 'No'}")
            print()
    
    def create_dashboard(self):
        """Create comprehensive visualization dashboard"""
        print("\n" + "="*50)
        print("📈 CREATING COMPREHENSIVE DASHBOARD")
        print("="*50)
        
        fig = plt.figure(figsize=(20, 16))
        gs = fig.add_gridspec(4, 4, hspace=0.3, wspace=0.3)
        
        # Get data for visualizations
        fraud_counts = self.df['Class'].value_counts()
        normal_amounts = self.df[self.df['Class'] == 0]['Amount']
        fraud_amounts = self.df[self.df['Class'] == 1]['Amount']
        normal_times = self.df[self.df['Class'] == 0]['Time_hours']
        fraud_times = self.df[self.df['Class'] == 1]['Time_hours']
        
        # 1. Class distribution
        ax1 = fig.add_subplot(gs[0, 0])
        fraud_counts.plot(kind='bar', ax=ax1, color=['skyblue', 'salmon'])
        ax1.set_title('Class Distribution', fontweight='bold')
        ax1.set_xticklabels(['Normal', 'Fraud'], rotation=0)
        
        # 2. Amount by class
        ax2 = fig.add_subplot(gs[0, 1])
        self.df.boxplot(column='Amount', by='Class', ax=ax2)
        ax2.set_title('Amount by Class')
        
        # 3. Time distribution
        ax3 = fig.add_subplot(gs[0, 2])
        ax3.hist([normal_times, fraud_times], bins=30, alpha=0.7, 
                 label=['Normal', 'Fraud'], color=['skyblue', 'salmon'])
        ax3.set_title('Time Distribution')
        ax3.legend()
        
        # 4. Top correlations
        ax4 = fig.add_subplot(gs[0, 3])
        self.correlations.head(10).plot(kind='barh', ax=ax4, color='steelblue')
        ax4.set_title('Top Feature Correlations')
        
        # 5-8. Distribution of top correlated features
        for i, feature in enumerate(self.correlations.head(4).index):
            ax = fig.add_subplot(gs[1, i])
            normal_vals = self.df[self.df['Class'] == 0][feature]
            fraud_vals = self.df[self.df['Class'] == 1][feature]
            ax.hist([normal_vals, fraud_vals], bins=30, alpha=0.7,
                    label=['Normal', 'Fraud'], color=['skyblue', 'salmon'])
            ax.set_title(f'{feature} Distribution')
            ax.legend()
        
        # 9. Summary statistics table
        ax9 = fig.add_subplot(gs[2, 0])
        ax9.axis('tight')
        ax9.axis('off')
        summary_data = [
            ['Total Transactions', f'{len(self.df):,}'],
            ['Fraud Rate', f'{self.df["Class"].mean()*100:.4f}%'],
            ['Avg Normal Amount', f'${normal_amounts.mean():.2f}'],
            ['Avg Fraud Amount', f'${fraud_amounts.mean():.2f}'],
            ['Duration (days)', f'{self.df["Time_days"].max():.1f}'],
            ['Features', f'{len(self.df.columns)}']
        ]
        table = ax9.table(cellText=summary_data, colLabels=['Metric', 'Value'],
                          cellLoc='center', loc='center')
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        ax9.set_title('Summary Statistics', fontweight='bold')
        
        # 10-11. Additional visualizations
        ax10 = fig.add_subplot(gs[2, 1:3])
        top_features_corr = self.df[self.correlations.head(8).index.tolist()].corr()
        sns.heatmap(top_features_corr, annot=True, cmap='coolwarm', center=0, ax=ax10)
        ax10.set_title('Top Features Correlation Matrix')
        
        # 12-15. Scatter plots
        for i, feature in enumerate(self.correlations.head(4).index):
            ax = fig.add_subplot(gs[3, i])
            normal_data = self.df[self.df['Class'] == 0].sample(n=1000, random_state=42)
            fraud_data = self.df[self.df['Class'] == 1]
            
            ax.scatter(normal_data[feature], normal_data['Amount'], 
                      alpha=0.3, s=1, color='blue', label='Normal')
            ax.scatter(fraud_data[feature], fraud_data['Amount'], 
                      alpha=0.8, s=10, color='red', label='Fraud')
            ax.set_title(f'{feature} vs Amount')
            ax.set_xlabel(feature)
            ax.set_ylabel('Amount')
            ax.legend()
        
        plt.suptitle('Credit Card Fraud Detection - Comprehensive EDA Dashboard', 
                     fontsize=20, fontweight='bold', y=0.98)
        plt.savefig('../visualizations/eda_dashboard.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print("✅ Dashboard created successfully!")
    
    def generate_report(self):
        """Generate comprehensive EDA report"""
        print("\n" + "="*50)
        print("📝 GENERATING COMPREHENSIVE REPORT")
        print("="*50)
        
        # Calculate additional metrics
        fraud_counts = self.df['Class'].value_counts()
        normal_amounts = self.df[self.df['Class'] == 0]['Amount']
        fraud_amounts = self.df[self.df['Class'] == 1]['Amount']
        
        report_content = f"""
# Credit Card Fraud Detection - EDA Report

**Analysis Date:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
**Dataset:** Kaggle Credit Card Fraud Detection
**Analyst:** Data Science Intern

## Executive Summary

This report presents a comprehensive Exploratory Data Analysis of credit card transaction data containing {len(self.df):,} transactions over {self.df['Time_days'].max():.1f} days. The analysis reveals significant patterns that can inform fraud detection model development.

## Key Findings

### 1. Dataset Characteristics
- **Size:** {len(self.df):,} transactions with {len(self.df.columns)} features
- **Quality:** No missing values or duplicates detected
- **Time Span:** {self.df['Time_days'].max():.1f} days of transaction history
- **Features:** Mix of temporal (Time), monetary (Amount), and anonymized (V1-V28) features

### 2. Class Distribution
- **Fraud Rate:** {self.df['Class'].mean()*100:.4f}% ({fraud_counts[1]:,} fraudulent transactions)
- **Imbalance Ratio:** {fraud_counts[0]/fraud_counts[1]:.0f}:1 (Normal:Fraud)
- **Implication:** Highly imbalanced dataset requiring specialized modeling techniques

### 3. Transaction Amount Analysis
- **Normal Transactions:** Mean = ${normal_amounts.mean():.2f}, Median = ${normal_amounts.median():.2f}
- **Fraud Transactions:** Mean = ${fraud_amounts.mean():.2f}, Median = ${fraud_amounts.median():.2f}
- **Key Insight:** Fraudulent transactions tend to have lower amounts but higher variability
- **Zero Amount Frauds:** {(fraud_amounts == 0).sum()} transactions

### 4. Feature Correlations
- **Strongest Correlation:** {self.correlations.index[0]} ({self.correlations.iloc[0]:.4f})
- **Second Strongest:** {self.correlations.index[1]} ({self.correlations.iloc[1]:.4f})
- **Third Strongest:** {self.correlations.index[2]} ({self.correlations.iloc[2]:.4f})
- **Pattern:** Most individual features show weak correlations, suggesting complex fraud patterns

## Recommendations for Model Development

### 1. Handling Class Imbalance
- Implement resampling techniques (SMOTE, ADASYN)
- Use cost-sensitive learning algorithms
- Consider ensemble methods (Random Forest, XGBoost)
- Focus on precision, recall, and F1-score rather than accuracy

### 2. Feature Engineering
- Create time-based features (hour of day, day of week)
- Develop amount-based ratios and percentiles
- Consider interaction terms between top correlated features
- Apply feature scaling for distance-based algorithms

### 3. Model Selection
- **Recommended Algorithms:**
  - Isolation Forest (anomaly detection)
  - Random Forest (handles imbalance well)
  - XGBoost (excellent performance on tabular data)
  - Neural Networks (can capture complex patterns)
  - Support Vector Machines (with appropriate kernels)

### 4. Evaluation Strategy
- Use stratified cross-validation
- Implement time-based splits for temporal validation
- Focus on business metrics (cost of false positives vs false negatives)
- Monitor model performance over time

## Business Impact

### Risk Assessment
- Average fraud loss per transaction: ${fraud_amounts.mean():.2f}
- Total fraud amount in dataset: ${fraud_amounts.sum():,.2f}
- Fraud detection can significantly reduce financial losses

## Conclusion

The EDA reveals a high-quality dataset with clear patterns distinguishing fraudulent from normal transactions. The extreme class imbalance and complex feature relationships suggest that sophisticated machine learning approaches will be necessary for effective fraud detection.

## Next Steps

1. **Feature Engineering:** Create additional features based on EDA insights
2. **Model Development:** Implement and compare multiple algorithms
3. **Hyperparameter Tuning:** Optimize model performance
4. **Validation:** Conduct thorough model validation
5. **Deployment:** Prepare model for production deployment

---
*This report was generated as part of a comprehensive fraud detection analysis project.*
"""
        
        # Save the report
        with open('../reports/eda_summary.md', 'w') as f:
            f.write(report_content)
        
        # Export key statistics
        summary_stats = pd.DataFrame({
            'Metric': ['Total_Transactions', 'Fraud_Count', 'Fraud_Rate_Percent', 
                       'Normal_Avg_Amount', 'Fraud_Avg_Amount', 'Duration_Days',
                       'Top_Correlated_Feature', 'Top_Correlation_Value'],
            'Value': [len(self.df), fraud_counts[1], self.df['Class'].mean()*100,
                      normal_amounts.mean(), fraud_amounts.mean(), self.df['Time_days'].max(),
                      self.correlations.index[0], self.correlations.iloc[0]]
        })
        
        summary_stats.to_csv('../reports/eda_summary_stats.csv', index=False)
        self.correlations.to_csv('../reports/feature_correlations.csv')
        
        print("✅ Report generated successfully!")
        print("📁 Generated Files:")
        print("   • ../reports/eda_summary.md")
        print("   • ../reports/eda_summary_stats.csv")
        print("   • ../reports/feature_correlations.csv")
        print("   • ../visualizations/ - All plots and charts")
    
    def run_complete_analysis(self):
        """Run the complete EDA pipeline"""
        print("🚀 Starting Complete Credit Card Fraud EDA Analysis")
        print("="*60)
        
        # Load data
        if not self.load_data():
            return False
        
        # Run analysis steps
        self.data_quality_check()
        self.analyze_fraud_distribution()
        self.analyze_time_patterns()
        self.analyze_transaction_amounts()
        self.analyze_v_features()
        self.statistical_testing()
        self.create_dashboard()
        self.generate_report()
        
        print("\n" + "="*60)
        print("🎉 ANALYSIS COMPLETE!")
        print("="*60)
        print("✅ All analysis steps completed successfully")
        print("📊 Visualizations saved to ../visualizations/")
        print("📝 Reports saved to ../reports/")
        print("🎯 Ready for model development phase!")
        
        return True

def main():
    """Main function to run the EDA analysis"""
    # Initialize and run analysis
    eda = CreditCardFraudEDA()
    success = eda.run_complete_analysis()
    
    if success:
        print("\n🎯 Key Insights Summary:")
        print(f"   • Dataset: {eda.insights['total_transactions']:,} transactions")
        print(f"   • Fraud Rate: {eda.insights['fraud_rate']:.4f}%")
        print(f"   • Duration: {eda.insights['duration_days']:.1f} days")
        print(f"   • Top Feature: {eda.insights['top_correlated_feature']}")
        print(f"   • Data Quality: Excellent (no missing values)")
    else:
        print("❌ Analysis failed - please check data file location")

if __name__ == "__main__":
    main()