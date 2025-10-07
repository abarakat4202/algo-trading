#!/usr/bin/env python3
"""
Google Colab Setup Automation Script
====================================

This script automates the setup of the XAU/USD Trading System in Google Colab.
It handles:
- Environment setup and dependency installation
- Git repository cloning/syncing
- Google Drive mounting and data management
- Model and checkpoint management
- Configuration synchronization

Usage in Colab:
    !python setup_colab.py --mode full --repo-url <your-github-repo>
"""

import os
import sys
import subprocess
import argparse
import json
import yaml
from pathlib import Path
from typing import Dict, Any, Optional
import logging

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class ColabSetupManager:
    """Manages Google Colab environment setup for the trading system."""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.project_root = Path("/content/trading-system")
        self.drive_root = Path("/content/drive/MyDrive/trading-system")
        self.data_dir = self.project_root / "data"
        self.models_dir = self.project_root / "models"
        self.outputs_dir = self.project_root / "outputs"
        
    def setup_environment(self):
        """Setup the Colab environment with all dependencies."""
        logger.info("🚀 Setting up Google Colab environment...")
        
        # Update system packages
        self._run_command("apt-get update")
        self._run_command("apt-get install -y git wget curl unzip")
        
        # Install Python dependencies
        self._install_python_dependencies()
        
        # Setup CUDA if available
        self._setup_cuda()
        
        logger.info("✅ Environment setup complete!")
        
    def _install_python_dependencies(self):
        """Install Python dependencies optimized for Colab."""
        logger.info("📦 Installing Python dependencies...")
        
        # Install from requirements
        requirements_file = self.project_root / "colab" / "requirements_colab.txt"
        if requirements_file.exists():
            self._run_command(f"pip install -r {requirements_file}")
        else:
            # Fallback to core dependencies
            core_deps = [
                "torch>=2.0.0",
                "pandas>=1.5.0",
                "numpy>=1.21.0",
                "scikit-learn>=1.1.0",
                "matplotlib>=3.5.0",
                "seaborn>=0.11.0",
                "PyYAML>=6.0",
                "tensorboard>=2.10.0",
                "wandb>=0.13.0",
                "google-colab",
                "ipywidgets>=7.7.0",
                "google-cloud-storage>=2.5.0",
                "GitPython>=3.1.0"
            ]
            for dep in core_deps:
                self._run_command(f"pip install {dep}")
                
    def _setup_cuda(self):
        """Setup CUDA environment if available."""
        try:
            import torch
            if torch.cuda.is_available():
                logger.info(f"🎮 CUDA available: {torch.cuda.get_device_name(0)}")
                logger.info(f"🎮 CUDA version: {torch.version.cuda}")
            else:
                logger.info("⚠️ CUDA not available, using CPU")
        except ImportError:
            logger.warning("⚠️ PyTorch not installed yet, CUDA check skipped")
            
    def setup_git_repository(self, repo_url: str, branch: str = "main"):
        """Clone or update the Git repository."""
        logger.info(f"📁 Setting up Git repository: {repo_url}")
        
        if self.project_root.exists():
            # Update existing repository
            logger.info("🔄 Updating existing repository...")
            os.chdir(self.project_root)
            self._run_command("git fetch origin")
            self._run_command(f"git checkout {branch}")
            self._run_command("git pull origin main")
        else:
            # Clone new repository
            logger.info("📥 Cloning repository...")
            self._run_command(f"git clone {repo_url} {self.project_root}")
            os.chdir(self.project_root)
            self._run_command(f"git checkout {branch}")
            
        logger.info("✅ Git repository setup complete!")
        
    def setup_google_drive(self):
        """Mount Google Drive and setup data directories."""
        logger.info("☁️ Setting up Google Drive...")
        
        try:
            from google.colab import drive
            drive.mount('/content/drive')
            logger.info("✅ Google Drive mounted successfully!")
            
            # Create directory structure in Drive
            self._create_drive_directories()
            
        except ImportError:
            logger.warning("⚠️ Google Colab not detected, skipping Drive mount")
            
    def _create_drive_directories(self):
        """Create necessary directories in Google Drive."""
        directories = [
            self.drive_root,
            self.drive_root / "data",
            self.drive_root / "models",
            self.drive_root / "outputs",
            self.drive_root / "logs",
            self.drive_root / "configs"
        ]
        
        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)
            logger.info(f"📁 Created directory: {directory}")
            
    def setup_data_management(self):
        """Setup data management between local and cloud storage."""
        logger.info("📊 Setting up data management...")
        
        # Create local data directories
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.outputs_dir.mkdir(parents=True, exist_ok=True)
        
        # Setup data synchronization
        self._setup_data_sync()
        
        logger.info("✅ Data management setup complete!")
        
    def _setup_data_sync(self):
        """Setup data synchronization between local and Drive."""
        sync_script = self.project_root / "colab" / "sync_data.py"
        if sync_script.exists():
            logger.info("🔄 Data sync script found, will be available for use")
        else:
            # Create basic sync script
            self._create_sync_script()
            
    def _create_sync_script(self):
        """Create a basic data synchronization script."""
        sync_script_content = '''#!/usr/bin/env python3
"""
Data Synchronization Script for Google Colab
"""
import shutil
from pathlib import Path

def sync_to_drive():
    """Sync local data to Google Drive."""
    local_root = Path("/content/trading-system")
    drive_root = Path("/content/drive/MyDrive/trading-system")
    
    # Sync outputs
    if (local_root / "outputs").exists():
        shutil.copytree(local_root / "outputs", drive_root / "outputs", dirs_exist_ok=True)
        print("✅ Outputs synced to Drive")
    
    # Sync models
    if (local_root / "models").exists():
        shutil.copytree(local_root / "models", drive_root / "models", dirs_exist_ok=True)
        print("✅ Models synced to Drive")

def sync_from_drive():
    """Sync data from Google Drive to local."""
    local_root = Path("/content/trading-system")
    drive_root = Path("/content/drive/MyDrive/trading-system")
    
    # Sync data
    if (drive_root / "data").exists():
        shutil.copytree(drive_root / "data", local_root / "data", dirs_exist_ok=True)
        print("✅ Data synced from Drive")
'''
        
        sync_script = self.project_root / "colab" / "sync_data.py"
        sync_script.write_text(sync_script_content)
        logger.info("📝 Created data sync script")
        
    def setup_configuration(self):
        """Setup configuration files for Colab environment."""
        logger.info("⚙️ Setting up configuration...")
        
        # Create Colab-specific config
        colab_config = self._create_colab_config()
        
        # Save config
        config_file = self.project_root / "config_colab.yaml"
        with open(config_file, 'w') as f:
            yaml.dump(colab_config, f, default_flow_style=False)
            
        logger.info("✅ Configuration setup complete!")
        
    def _create_colab_config(self) -> Dict[str, Any]:
        """Create Colab-optimized configuration."""
        return {
            'data': {
                'training_file': 'data/raw/xauusd_15m_1year2024.csv',
                'sequence_length': 96,
                'forecast_horizon': 4,
                'batch_size': 32,  # Smaller for Colab
                'use_parallel_processing': False  # Disable for Colab
            },
            'models': {
                'temporal_fusion_transformer': {
                    'hidden_dim': 128,  # Reduced for Colab
                    'num_heads': 4,
                    'num_layers': 2,
                    'batch_size': 32
                },
                'enhanced_multiscale_transformer': {
                    'd_model': 128,
                    'nhead': 4,
                    'num_layers': 2,
                    'batch_size': 32
                },
                'optimized_hierarchical_lstm': {
                    'hidden_size': 128,
                    'num_layers': 2,
                    'batch_size': 32
                }
            },
            'training': {
                'primary_model': 'optimized_hierarchical_lstm',
                'epochs': 20,  # Reduced for Colab
                'use_mixed_precision': True,
                'use_model_compilation': False,  # Disable for Colab
                'cpu_workers': 2  # Reduced for Colab
            },
            'ensemble': {
                'models': ['optimized_hierarchical_lstm'],  # Single model for Colab
                'method': 'bayesian'
            },
            'logging': {
                'level': 'INFO',
                'log_file': 'logs/colab_training.log',
                'enable_file_logging': True,
                'enable_console_logging': True
            },
            'colab': {
                'use_drive_storage': True,
                'auto_sync': True,
                'gpu_optimization': True
            }
        }
        
    def setup_wandb(self, api_key: Optional[str] = None):
        """Setup Weights & Biases for experiment tracking."""
        logger.info("📊 Setting up Weights & Biases...")
        
        if api_key:
            self._run_command(f"wandb login {api_key}")
            logger.info("✅ W&B API key configured")
        else:
            logger.info("⚠️ W&B API key not provided, manual login required")
            
    def setup_tensorboard(self):
        """Setup TensorBoard for monitoring."""
        logger.info("📈 Setting up TensorBoard...")
        
        # Create logs directory
        logs_dir = self.project_root / "logs"
        logs_dir.mkdir(exist_ok=True)
        
        logger.info("✅ TensorBoard setup complete!")
        logger.info("💡 Run 'tensorboard --logdir=logs' to start monitoring")
        
    def verify_setup(self):
        """Verify that the setup is working correctly."""
        logger.info("🔍 Verifying setup...")
        
        checks = [
            ("Python version", self._check_python_version),
            ("PyTorch", self._check_pytorch),
            ("CUDA", self._check_cuda),
            ("Project structure", self._check_project_structure),
            ("Configuration", self._check_configuration)
        ]
        
        results = {}
        for name, check_func in checks:
            try:
                result = check_func()
                results[name] = result
                status = "✅" if result else "❌"
                logger.info(f"{status} {name}: {'OK' if result else 'FAILED'}")
            except Exception as e:
                results[name] = False
                logger.error(f"❌ {name}: ERROR - {e}")
                
        return results
        
    def _check_python_version(self) -> bool:
        """Check Python version."""
        return sys.version_info >= (3, 8)
        
    def _check_pytorch(self) -> bool:
        """Check PyTorch installation."""
        try:
            import torch
            return True
        except ImportError:
            return False
            
    def _check_cuda(self) -> bool:
        """Check CUDA availability."""
        try:
            import torch
            return torch.cuda.is_available()
        except ImportError:
            return False
            
    def _check_project_structure(self) -> bool:
        """Check project structure."""
        required_dirs = [self.data_dir, self.models_dir, self.outputs_dir]
        return all(d.exists() for d in required_dirs)
        
    def _check_configuration(self) -> bool:
        """Check configuration files."""
        config_file = self.project_root / "config_colab.yaml"
        return config_file.exists()
        
    def _run_command(self, command: str) -> bool:
        """Run a shell command and return success status."""
        try:
            result = subprocess.run(command, shell=True, check=True, 
                                  capture_output=True, text=True)
            return True
        except subprocess.CalledProcessError as e:
            logger.error(f"Command failed: {command}")
            logger.error(f"Error: {e.stderr}")
            return False
            
    def print_setup_summary(self):
        """Print a summary of the setup."""
        print("\n" + "="*60)
        print("🎉 GOOGLE COLAB SETUP COMPLETE!")
        print("="*60)
        print(f"📁 Project root: {self.project_root}")
        print(f"☁️ Drive root: {self.drive_root}")
        print("\n📋 Next steps:")
        print("1. Upload your data to Google Drive")
        print("2. Run: python scripts/train_optimized_enhanced.py --config config_colab.yaml")
        print("3. Monitor training with: tensorboard --logdir=logs")
        print("4. Sync results with: python colab/sync_data.py")
        print("\n💡 Tips:")
        print("- Use GPU runtime for faster training")
        print("- Enable auto-sync to save models to Drive")
        print("- Use W&B for experiment tracking")
        print("="*60)


def main():
    """Main setup function."""
    parser = argparse.ArgumentParser(description="Setup XAU/USD Trading System in Google Colab")
    parser.add_argument("--mode", choices=["full", "minimal", "update"], default="full",
                       help="Setup mode")
    parser.add_argument("--repo-url", required=True, help="GitHub repository URL")
    parser.add_argument("--branch", default="main", help="Git branch to use")
    parser.add_argument("--wandb-key", help="Weights & Biases API key")
    parser.add_argument("--config", help="Path to configuration file")
    
    args = parser.parse_args()
    
    # Load configuration
    config = {}
    if args.config and Path(args.config).exists():
        with open(args.config, 'r') as f:
            config = yaml.safe_load(f)
    
    # Initialize setup manager
    setup_manager = ColabSetupManager(config)
    
    try:
        if args.mode == "full":
            # Full setup
            setup_manager.setup_environment()
            setup_manager.setup_git_repository(args.repo_url, args.branch)
            setup_manager.setup_google_drive()
            setup_manager.setup_data_management()
            setup_manager.setup_configuration()
            setup_manager.setup_wandb(args.wandb_key)
            setup_manager.setup_tensorboard()
            
        elif args.mode == "minimal":
            # Minimal setup
            setup_manager.setup_environment()
            setup_manager.setup_git_repository(args.repo_url, args.branch)
            setup_manager.setup_configuration()
            
        elif args.mode == "update":
            # Update existing setup
            setup_manager.setup_git_repository(args.repo_url, args.branch)
            setup_manager.setup_environment()
            
        # Verify setup
        results = setup_manager.verify_setup()
        
        # Print summary
        setup_manager.print_setup_summary()
        
        # Check if all verifications passed
        if all(results.values()):
            print("\n🎉 All checks passed! Setup is ready.")
        else:
            print("\n⚠️ Some checks failed. Please review the setup.")
            
    except Exception as e:
        logger.error(f"Setup failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()


