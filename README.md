# 🧠 Brain Tumor Segmentation AI Tool

Professional medical image analysis application for healthcare professionals, powered by advanced U-Net deep learning architecture.

## ✨ Features

### 🎯 **Core Functionality**
- **AI-Powered Segmentation**: Advanced U-Net model for precise tumor identification
- **Multi-Modal Analysis**: Processes FLAIR and T1CE MRI sequences
- **Real-Time Processing**: Fast inference with optimized TensorFlow backend
- **Clinical-Grade Accuracy**: Professional medical imaging analysis

### 📊 **Advanced Visualizations**
- **Interactive 3D Analysis**: Professional surface plots and scatter visualizations
- **Comprehensive Analytics**: Statistical dashboards with multiple chart types
- **Multi-Panel Views**: Detailed slice-by-slice analysis
- **Real-Time Metrics**: Live confidence scoring and area calculations

### 📋 **Professional Reporting**
- **Medical Reports**: Clinical-standard analysis documentation
- **Export Options**: Download reports in multiple formats
- **Statistical Summary**: Comprehensive tumor volume analysis
- **Quality Metrics**: Model performance indicators

### 🎨 **User Experience**
- **Tabbed Interface**: Organized sections for different analysis types
- **Responsive Design**: Professional medical interface
- **Progress Tracking**: Real-time analysis progress indicators
- **Interactive Controls**: Mouse-driven 3D navigation

## 🛠️ **Technology Stack**

- **Frontend**: Streamlit 1.47.0 - Professional web interface
- **AI/ML**: TensorFlow 2.19.0 - Deep learning inference
- **Computer Vision**: OpenCV 4.8.1 - Image processing
- **Medical Imaging**: NiBabel 5.2.0 - NIfTI file handling
- **Visualization**: Plotly 5.18.0 - Interactive charts and 3D graphics
- **Scientific Computing**: NumPy, SciPy, Scikit-learn

## 🚀 **Quick Start**

### **Prerequisites**
- Python 3.8-3.11 (TensorFlow compatible)
- Windows/Linux/macOS
- 8GB+ RAM recommended
- Trained model file (`my_model.keras`)

### **Installation**

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd brain-tumor-analyzer
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the application**
   ```bash
   streamlit run brain_tumor_analyzer.py --server.port 8508
   ```

4. **Open in browser**
   ```
   http://localhost:8508
   ```

## 📁 **File Structure**

```
brain-tumor-analyzer/
├── brain_tumor_analyzer.py          # Main application
├── my_model.keras                   # Trained U-Net model
├── requirements.txt                 # Python dependencies
├── README.md                       # This file
├── QUICK_START.md                  # Quick setup guide
├── DEPLOYMENT_GUIDE.md             # Production deployment
└── brain_tumor_segmentation_using_u_net_final.ipynb  # Training notebook
```

## 🎯 **Usage Instructions**

### **1. Upload MRI Scans**
- **FLAIR Sequence**: T2-weighted FLAIR MRI (.nii/.nii.gz)
- **T1CE Sequence**: T1-weighted contrast-enhanced MRI (.nii/.nii.gz)

### **2. Run Analysis**
- Click "🔬 Start AI Analysis" for real data
- Click "🔬 Start Demo Analysis" for demonstration

### **3. Explore Results**
- **🔍 Detailed Analysis**: Comprehensive slice visualization
- **📊 Analytics Dashboard**: Statistical analysis and metrics
- **🧠 3D Visualization**: Interactive 3D tumor analysis
- **📋 Medical Report**: Professional clinical documentation

## 🧪 **Tumor Classification**

The AI model identifies four distinct regions:

1. **Background** (Class 0) - Normal brain tissue
2. **Necrotic Core** (Class 1) - Non-enhancing tumor core
3. **Edema** (Class 2) - Peritumoral swelling
4. **Enhancing Tumor** (Class 3) - Active tumor growth regions

## 📊 **Model Performance**

- **Architecture**: U-Net with Dice coefficient optimization
- **Input Resolution**: 128x128 pixels per slice
- **Input Channels**: 2 (FLAIR + T1CE)
- **Output Classes**: 4 (Background, Necrotic, Edema, Enhancing)
- **Training Dataset**: BraTS Challenge dataset

## 🔧 **Configuration**

### **System Requirements**
- **Minimum**: 4GB RAM, 2GB disk space
- **Recommended**: 8GB+ RAM, 5GB disk space
- **GPU**: Optional (CUDA-compatible for faster inference)

### **Environment Variables**
```bash
# Optional: Disable oneDNN optimizations if needed
export TF_ENABLE_ONEDNN_OPTS=0

# Optional: GPU memory growth
export TF_FORCE_GPU_ALLOW_GROWTH=true
```

## 📋 **Demo Mode**

When dependencies are missing, the application runs in demo mode:
- Synthetic tumor data generation
- Full interface functionality
- All visualization features
- Report generation capabilities

## ⚠️ **Medical Disclaimer**

This tool is for research and educational purposes only. All AI-generated results must be reviewed and validated by qualified medical professionals before any clinical decision-making.

## 🔒 **Privacy & Security**

- All processing is done locally
- No data is sent to external servers
- Temporary files are automatically cleaned up
- HIPAA-compliant when properly deployed

## 🐛 **Troubleshooting**

### **Common Issues**

1. **TensorFlow Installation**
   ```bash
   pip install tensorflow==2.19.0
   ```

2. **Model Loading Errors**
   - Ensure `my_model.keras` is in the project directory
   - Check Python version compatibility (3.8-3.11)

3. **Memory Issues**
   - Reduce image resolution
   - Close other applications
   - Use smaller batch sizes

4. **Port Already in Use**
   ```bash
   streamlit run brain_tumor_analyzer.py --server.port 8509
   ```

## 📝 **Version History**

- **v2.0.0**: Complete rewrite with enhanced visualizations and tabbed interface
- **v1.5.0**: Added 3D visualization capabilities
- **v1.0.0**: Initial release with basic segmentation

## 👥 **Contributing**

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## 📜 **License**

This project is licensed under the MIT License - see the LICENSE file for details.

## 🤝 **Support**

For technical support or questions:
- Create an issue in the repository
- Check the troubleshooting section
- Review the deployment guide

---

**Made with ❤️ for the medical community**
