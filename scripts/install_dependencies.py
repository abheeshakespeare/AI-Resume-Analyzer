"""
Installation script for AI Resume Analyzer dependencies
Run this script to install all required packages
"""

import subprocess
import sys
import os

def install_package(package):
    """Install a package using pip."""
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", package])
        print(f"✅ Successfully installed {package}")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Failed to install {package}: {e}")
        return False

def install_spacy_model():
    """Install spaCy English model."""
    try:
        subprocess.check_call([sys.executable, "-m", "spacy", "download", "en_core_web_sm"])
        print("✅ Successfully installed spaCy English model")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Failed to install spaCy model: {e}")
        return False

def main():
    """Main installation function."""
    print("🚀 Installing AI Resume Analyzer dependencies...")
    
    # Read requirements from file
    requirements_file = "requirements.txt"
    if os.path.exists(requirements_file):
        with open(requirements_file, 'r') as f:
            packages = [line.strip() for line in f if line.strip() and not line.startswith('#')]
    else:
        # Fallback list if requirements.txt is not found
        packages = [
            "streamlit>=1.28.0",
            "PyMuPDF>=1.23.0",
            "sentence-transformers>=2.2.2",
            "spacy>=3.7.0",
            "numpy>=1.24.0",
            "pandas>=2.0.0",
            "reportlab>=4.0.0",
            "scikit-learn>=1.3.0",
            "torch>=2.0.0",
            "transformers>=4.30.0"
        ]
    
    # Install packages
    failed_packages = []
    for package in packages:
        if not install_package(package):
            failed_packages.append(package)
    
    # Install spaCy model
    print("\n📦 Installing spaCy English model...")
    if not install_spacy_model():
        failed_packages.append("en_core_web_sm")
    
    # Summary
    print("\n" + "="*50)
    if failed_packages:
        print(f"❌ Installation completed with {len(failed_packages)} failures:")
        for package in failed_packages:
            print(f"   - {package}")
        print("\nPlease install failed packages manually.")
    else:
        print("✅ All dependencies installed successfully!")
        print("\nYou can now run the application with:")
        print("streamlit run app.py")
    
    print("="*50)

if __name__ == "__main__":
    main()
