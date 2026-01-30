"""
Test script to verify the XGBoost Imbalanced ML Project works correctly
"""

import sys
import traceback

def test_imports():
    """Test if all required libraries can be imported"""
    print("🔍 Testing imports...")
    
    try:
        import numpy as np
        import pandas as pd
        import matplotlib.pyplot as plt
        import seaborn as sns
        from sklearn.datasets import make_classification
        from sklearn.model_selection import train_test_split
        from sklearn.preprocessing import StandardScaler
        from sklearn.metrics import confusion_matrix, classification_report
        from sklearn.ensemble import RandomForestClassifier
        from imblearn.over_sampling import SMOTE
        import xgboost as xgb
        
        print("   ✅ All core libraries imported successfully")
        return True
    except ImportError as e:
        print(f"   ❌ Import error: {e}")
        print("   💡 Please install missing libraries using: pip install -r requirements.txt")
        return False

def test_project_class():
    """Test if the main project class can be instantiated"""
    print("\n🔍 Testing project class...")
    
    try:
        from xgboost_imbalanced_ml_project import ImbalancedMLProject
        
        project = ImbalancedMLProject()
        print("   ✅ ImbalancedMLProject class instantiated successfully")
        return True, project
    except Exception as e:
        print(f"   ❌ Error instantiating project class: {e}")
        traceback.print_exc()
        return False, None

def test_dataset_creation(project):
    """Test dataset creation functionality"""
    print("\n🔍 Testing dataset creation...")
    
    try:
        X, y = project.create_imbalanced_dataset(n_samples=1000, n_features=10, imbalance_ratio=0.1)
        
        # Verify dataset properties
        assert X.shape[0] == 1000, f"Expected 1000 samples, got {X.shape[0]}"
        assert X.shape[1] == 10, f"Expected 10 features, got {X.shape[1]}"
        assert len(y) == 1000, f"Expected 1000 labels, got {len(y)}"
        
        # Check class imbalance
        unique, counts = np.unique(y, return_counts=True)
        minority_ratio = min(counts) / sum(counts)
        assert 0.05 <= minority_ratio <= 0.15, f"Imbalance ratio {minority_ratio:.3f} not in expected range"
        
        print(f"   ✅ Dataset created: {X.shape[0]} samples, {X.shape[1]} features")
        print(f"   ✅ Class distribution: {dict(zip(unique, counts))}")
        return True, X, y
    except Exception as e:
        print(f"   ❌ Error creating dataset: {e}")
        traceback.print_exc()
        return False, None, None

def test_preprocessing(project, X, y):
    """Test data preprocessing functionality"""
    print("\n🔍 Testing data preprocessing...")
    
    try:
        project.preprocess_data(X, y, test_size=0.2)
        
        # Verify preprocessing results
        assert hasattr(project, 'X_train'), "X_train not created"
        assert hasattr(project, 'X_test'), "X_test not created"
        assert hasattr(project, 'y_train'), "y_train not created"
        assert hasattr(project, 'y_test'), "y_test not created"
        
        # Check shapes
        expected_train_size = int(0.8 * len(X))
        expected_test_size = len(X) - expected_train_size
        
        assert abs(len(project.X_train) - expected_train_size) <= 1, "Train set size incorrect"
        assert abs(len(project.X_test) - expected_test_size) <= 1, "Test set size incorrect"
        
        print(f"   ✅ Data split: {len(project.X_train)} train, {len(project.X_test)} test")
        return True
    except Exception as e:
        print(f"   ❌ Error in preprocessing: {e}")
        traceback.print_exc()
        return False

def test_model_training(project):
    """Test basic model training functionality"""
    print("\n🔍 Testing model training...")
    
    try:
        # Test SMOTE application
        project.apply_smote()
        assert hasattr(project, 'X_train_smote'), "SMOTE data not created"
        print("   ✅ SMOTE applied successfully")
        
        # Test baseline model training
        project.train_baseline_model()
        assert 'baseline' in project.models, "Baseline model not stored"
        assert 'baseline' in project.results, "Baseline results not stored"
        print("   ✅ Baseline model trained")
        
        # Test XGBoost with weighting
        project.train_xgboost_weighted()
        assert 'xgb_weighted' in project.models, "XGBoost weighted model not stored"
        assert 'xgb_weighted' in project.results, "XGBoost weighted results not stored"
        print("   ✅ XGBoost weighted model trained")
        
        # Test XGBoost with SMOTE
        project.train_xgboost_smote()
        assert 'xgb_smote' in project.models, "XGBoost SMOTE model not stored"
        assert 'xgb_smote' in project.results, "XGBoost SMOTE results not stored"
        print("   ✅ XGBoost SMOTE model trained")
        
        return True
    except Exception as e:
        print(f"   ❌ Error in model training: {e}")
        traceback.print_exc()
        return False

def test_evaluation(project):
    """Test model evaluation functionality"""
    print("\n🔍 Testing model evaluation...")
    
    try:
        # Test model comparison
        comparison_df = project.compare_models()
        assert len(comparison_df) >= 3, "Not enough models in comparison"
        
        required_columns = ['Model', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC']
        for col in required_columns:
            assert col in comparison_df.columns, f"Missing column: {col}"
        
        print("   ✅ Model comparison completed")
        
        # Test individual model evaluation
        for model_key in project.results.keys():
            metrics = project.evaluate_model(model_key)
            assert 'precision' in metrics, f"Missing precision for {model_key}"
            assert 'recall' in metrics, f"Missing recall for {model_key}"
            assert 'f1_score' in metrics, f"Missing F1-score for {model_key}"
            assert 'roc_auc' in metrics, f"Missing ROC-AUC for {model_key}"
        
        print("   ✅ Individual model evaluations completed")
        return True, comparison_df
    except Exception as e:
        print(f"   ❌ Error in evaluation: {e}")
        traceback.print_exc()
        return False, None

def run_full_test():
    """Run complete test suite"""
    print("🚀 Starting XGBoost Imbalanced ML Project Test Suite")
    print("=" * 60)
    
    # Test 1: Imports
    if not test_imports():
        print("\n❌ Test suite failed at imports")
        return False
    
    # Test 2: Project class
    success, project = test_project_class()
    if not success:
        print("\n❌ Test suite failed at project class instantiation")
        return False
    
    # Test 3: Dataset creation
    success, X, y = test_dataset_creation(project)
    if not success:
        print("\n❌ Test suite failed at dataset creation")
        return False
    
    # Test 4: Preprocessing
    if not test_preprocessing(project, X, y):
        print("\n❌ Test suite failed at preprocessing")
        return False
    
    # Test 5: Model training
    if not test_model_training(project):
        print("\n❌ Test suite failed at model training")
        return False
    
    # Test 6: Evaluation
    success, comparison_df = test_evaluation(project)
    if not success:
        print("\n❌ Test suite failed at evaluation")
        return False
    
    print("\n" + "=" * 60)
    print("🎉 ALL TESTS PASSED!")
    print("✅ The XGBoost Imbalanced ML Project is working correctly")
    print("\n📊 Test Results Summary:")
    print(comparison_df.to_string(index=False))
    print("\n💡 You can now run the full project using:")
    print("   - run_quick_demo() for a fast demonstration")
    print("   - main() for the complete project with hyperparameter tuning")
    print("   - Open the Jupyter notebook for interactive execution")
    
    return True

if __name__ == "__main__":
    # Import numpy here for the test
    import numpy as np
    
    success = run_full_test()
    sys.exit(0 if success else 1)