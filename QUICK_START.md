#  Quick Start Guide

## Brain Tumor Segmentation AI Tool

### Prerequisites
- Python 3.8-3.11 (TensorFlow compatible)
- Trained model file: my_model.keras

### Installation

1. **Clone/Download the project**
   `ash
   cd brain-tumor-analyzer
   `

2. **Install dependencies**
   `ash
   pip install -r requirements.txt
   `

3. **Run the application**
   `ash
   streamlit run brain_tumor_analyzer.py --server.port 8508
   `

4. **Open browser**
   `
   http://localhost:8508
   `

### Usage
1. Upload FLAIR and T1CE MRI files (.nii/.nii.gz)
2. Click " Start AI Analysis"
3. Explore results in the tabbed interface

### Demo Mode
If dependencies are missing, the app runs in demo mode with synthetic data.

### Files Structure
- brain_tumor_analyzer.py - Main application
- my_model.keras - Trained U-Net model
- model_training_notebook.ipynb - Training notebook
- requirements.txt - Dependencies
- README.md - Full documentation

---
**Medical Disclaimer**: For research and educational purposes only.
