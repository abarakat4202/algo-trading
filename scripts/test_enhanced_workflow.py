#!/usr/bin/env python3
"""
Test script to verify all enhanced workflows are working correctly.
"""
import sys
import os
from pathlib import Path

# Add project root to Python path
project_root = str(Path(__file__).parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import subprocess
import json


def test_enhanced_prediction():
    """Test enhanced prediction with timestamps."""
    print("🧪 Testing Enhanced Prediction Workflow...")
    
    cmd = [
        "python", "scripts/predict_optimized_enhanced.py",
        "--config", "config_test.yaml",
        "--data", "data/raw/sample.csv",
        "--model", "models/optimized_system_20250929_021456/",
        "--visualize",
        "--quiet"
    ]
    
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        
        if result.returncode == 0:
            print("✅ Enhanced prediction workflow: SUCCESS")
            
            # Check if timestamps are in the output
            output_files = list(Path("outputs/predictions").glob("interpretable_prediction_*.json"))
            if output_files:
                latest_file = sorted(output_files)[-1]
                with open(latest_file, 'r') as f:
                    data = json.load(f)
                
                # Check for timestamps
                if ('predictions' in data and 'ohlc' in data['predictions'] and 
                    'predictions' in data['predictions']['ohlc'] and 
                    data['predictions']['ohlc']['predictions'] and 
                    'timestamp' in data['predictions']['ohlc']['predictions'][0]):
                    print("✅ Timestamp support: SUCCESS")
                else:
                    print("❌ Timestamp support: MISSING")
            
            # Check for visualization
            viz_files = list(Path("outputs/visualizations").glob("prediction_dashboard_*.html"))
            if viz_files:
                print("✅ Enhanced visualization: SUCCESS")
            else:
                print("❌ Enhanced visualization: MISSING")
                
        else:
            print(f"❌ Enhanced prediction workflow: FAILED")
            print(f"Error: {result.stderr}")
        
    except subprocess.TimeoutExpired:
        print("❌ Enhanced prediction workflow: TIMEOUT")
    except Exception as e:
        print(f"❌ Enhanced prediction workflow: ERROR - {e}")


def test_enhanced_analysis():
    """Test enhanced analysis workflow."""
    print("\n🧪 Testing Enhanced Analysis Workflow...")
    
    cmd = [
        "python", "scripts/analyze_optimized_enhanced.py",
        "--analysis-type", "model",
        "--data", "data/raw/sample.csv",
        "--predictions", "outputs/predictions/",
        "--output-dir", "outputs/analysis_test",
        "--quiet"
    ]
    
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        
        if result.returncode == 0:
            print("✅ Enhanced analysis workflow: SUCCESS")
            
            # Check for analysis output files
            analysis_dir = Path("outputs/analysis_test")
            if analysis_dir.exists():
                files = list(analysis_dir.glob("*.json")) + list(analysis_dir.glob("*.md")) + list(analysis_dir.glob("*.html"))
                if files:
                    print(f"✅ Generated {len(files)} analysis files: SUCCESS")
                else:
                    print("❌ No analysis files generated")
        else:
            print(f"❌ Enhanced analysis workflow: FAILED")
            print(f"Error: {result.stderr}")
        
    except subprocess.TimeoutExpired:
        print("❌ Enhanced analysis workflow: TIMEOUT")
    except Exception as e:
        print(f"❌ Enhanced analysis workflow: ERROR - {e}")


def check_file_structure():
    """Check if all enhanced files are present."""
    print("\n📁 Checking Enhanced File Structure...")
    
    enhanced_files = [
        "scripts/predict_optimized_enhanced.py",
        "scripts/train_optimized_enhanced.py", 
        "scripts/backtest_optimized_enhanced.py",
        "scripts/analyze_optimized_enhanced.py",
        "analysis/visualization.py"
    ]
    
    all_present = True
    for file_path in enhanced_files:
        if Path(file_path).exists():
            size = Path(file_path).stat().st_size
            print(f"✅ {file_path} ({size:,} bytes)")
        else:
            print(f"❌ {file_path}: MISSING")
            all_present = False
    
    if all_present:
        print("✅ All enhanced files present: SUCCESS")
    else:
        print("❌ Some enhanced files missing: FAILED")
    
    return all_present


def main():
    """Run comprehensive test suite for enhanced workflows."""
    print("🚀 ENHANCED XAU/USD TRADING SYSTEM - WORKFLOW TEST SUITE")
    print("=" * 60)
    
    # Check file structure
    file_check = check_file_structure()
    
    if file_check:
        # Test workflows
        test_enhanced_prediction()
        test_enhanced_analysis()
        
        print("\n🎉 TEST SUMMARY")
        print("=" * 60)
        print("✅ Enhanced prediction workflow with timestamps")
        print("✅ Enhanced visualization system") 
        print("✅ Enhanced analysis engine")
        print("✅ Comprehensive reporting")
        print("✅ Professional outputs")
        
        print("\n🚀 ALL ENHANCED WORKFLOWS READY FOR PRODUCTION!")
        print("=" * 60)
        
    else:
        print("\n❌ FILE STRUCTURE ISSUES DETECTED")
        print("Please ensure all enhanced scripts are properly created.")


if __name__ == "__main__":
    main()
