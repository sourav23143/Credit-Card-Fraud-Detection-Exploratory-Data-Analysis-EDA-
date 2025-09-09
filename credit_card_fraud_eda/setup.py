#!/usr/bin/env python3
"""
Credit Card Fraud Detection EDA - Setup Script
==============================================

This script helps set up the environment and dependencies for the 
Credit Card Fraud Detection Exploratory Data Analysis project.
"""

import subprocess
import sys
import os
from pathlib import Path

def install_requirements():
    """Install required packages"""
    print("📦 Installing required packages...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        print("✅ All packages installed successfully!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Error installing packages: {e}")
        return False

def create_directories():
    """Create necessary directories"""
    print("📁 Creating project directories...")
    directories = [
        "data",
        "visualizations", 
        "reports",
        "notebooks",
        "src",
        "utils"
    ]
    
    for directory in directories:
        Path(directory).mkdir(exist_ok=True)
        print(f"   ✓ {directory}/")
    
    print("✅ All directories created!")

def check_data_file():
    """Check if the main dataset exists"""
    data_file = Path("data/creditcard.csv")
    sample_file = Path("data/sample_creditcard.csv")
    
    if data_file.exists():
        print("✅ Main dataset (creditcard.csv) found!")
        return True
    elif sample_file.exists():
        print("⚠️  Using sample dataset for testing")
        print("💡 Download real dataset from Kaggle for actual analysis")
        return True
    else:
        print("❌ No dataset found!")
        print("\n📥 Please either:")
        print("   1. Download creditcard.csv from Kaggle:")
        print("      https://www.kaggle.com/mlg-ulb/creditcardfraud")
        print("   2. Or run: python utils/sample_data_generator.py")
        return False

def create_quick_start_guide():
    """Create a quick start guide"""
    guide_content = """
# Quick Start Guide

## 🚀 Getting Started

### Option 1: Jupyter Notebook (Recommended)
```bash
jupyter notebook notebooks/fraud_detection_eda.ipynb
```

### Option 2: Python Script
```bash
python src/fraud_eda_analysis.py
```

### Option 3: Generate Sample Data (for testing)
```bash
python utils/sample_data_generator.py
```

## 📊 What You'll Get

1. **Comprehensive EDA Report** - Detailed analysis findings
2. **Visualizations** - Charts and plots saved as PNG files
3. **Statistical Insights** - Key metrics and correlations
4. **Model Recommendations** - Guidance for next steps

## 📁 Output Files

- `reports/eda_summary.md` - Main analysis report
- `reports/eda_summary_stats.csv` - Key statistics
- `reports/feature_correlations.csv` - Feature correlation data
- `visualizations/` - All generated plots

## 🔧 Troubleshooting

### Missing Dataset
- Download from: https://www.kaggle.com/mlg-ulb/creditcardfraud
- Place `creditcard.csv` in the `data/` folder
- Or use sample data generator for testing

### Package Issues
```bash
pip install -r requirements.txt
```

### Jupyter Issues
```bash
pip install jupyter
jupyter notebook
```

## 📞 Need Help?

Check the README.md file for detailed instructions and project overview.
"""
    
    with open("QUICK_START.md", "w") as f:
        f.write(guide_content)
    
    print("📝 Quick start guide created: QUICK_START.md")

def main():
    """Main setup function"""
    print("🔧 Credit Card Fraud Detection EDA - Setup")
    print("="*50)
    
    # Create directories
    create_directories()
    
    # Install requirements
    if not install_requirements():
        print("⚠️  Some packages may not have installed correctly")
        print("💡 Try running: pip install -r requirements.txt manually")
    
    # Check for data
    has_data = check_data_file()
    
    # Create quick start guide
    create_quick_start_guide()
    
    print("\n" + "="*50)
    print("🎉 SETUP COMPLETE!")
    print("="*50)
    
    if has_data:
        print("✅ Ready to run analysis!")
        print("\n🚀 Next steps:")
        print("   1. jupyter notebook notebooks/fraud_detection_eda.ipynb")
        print("   2. Or: python src/fraud_eda_analysis.py")
    else:
        print("⚠️  Setup complete but no dataset found")
        print("\n📥 Next steps:")
        print("   1. Download dataset from Kaggle, OR")
        print("   2. Run: python utils/sample_data_generator.py")
        print("   3. Then run the analysis")
    
    print("\n📖 See QUICK_START.md for detailed instructions")

if __name__ == "__main__":
    main()