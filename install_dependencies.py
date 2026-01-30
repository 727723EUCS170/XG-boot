"""
Installation script for XGBoost Imbalanced ML Project dependencies
"""

import subprocess
import sys

def install_package(package):
    """Install a package using pip"""
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", package])
        return True
    except subprocess.CalledProcessError:
        return False

def main():
    """Install all required packages"""
    print("🚀 Installing XGBoost Imbalanced ML Project Dependencies")
    print("=" * 60)
    
    packages = [
        "xgboost>=1.7.0",
        "scikit-learn>=1.3.0", 
        "imbalanced-learn>=0.11.0",
        "pandas>=1.5.0",
        "numpy>=1.24.0",
        "matplotlib>=3.6.0",
        "seaborn>=0.12.0",
        "tqdm>=4.64.0"
    ]
    
    failed_packages = []
    
    for package in packages:
        print(f"\n📦 Installing {package}...")
        if install_package(package):
            print(f"   ✅ {package} installed successfully")
        else:
            print(f"   ❌ Failed to install {package}")
            failed_packages.append(package)
    
    print("\n" + "=" * 60)
    
    if not failed_packages:
        print("🎉 All packages installed successfully!")
        print("\n💡 You can now run:")
        print("   - python test_project.py (to test the installation)")
        print("   - python xgboost_imbalanced_ml_project.py (to run the project)")
        print("   - jupyter notebook XGBoost_Imbalanced_ML_Project.ipynb (for interactive use)")
    else:
        print(f"❌ Failed to install {len(failed_packages)} packages:")
        for package in failed_packages:
            print(f"   - {package}")
        print("\n💡 Try installing manually using:")
        print("   pip install -r requirements.txt")

if __name__ == "__main__":
    main()