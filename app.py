# app.py - Enhanced UI/UX version with Red & Black Theme
import streamlit as st
import numpy as np
import nibabel as nib
from config import *
from src.train_2d import create_model
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
import tempfile
import os

# Custom CSS for Red & Black Theme
st.markdown("""
<style>
    /* Main app styling */
    .stApp {
        background: linear-gradient(135deg, #0a0a0a 0%, #1a1a1a 50%, #2a1a1a 100%);
    }
    
    /* Header styling */
    .main-header {
        background: linear-gradient(90deg, #dc2626, #991b1b);
        padding: 2rem;
        border-radius: 15px;
        margin-bottom: 2rem;
        box-shadow: 0 8px 32px rgba(220, 38, 38, 0.3);
        border: 1px solid rgba(220, 38, 38, 0.2);
    }
    
    .main-title {
        color: white;
        font-size: 3rem;
        font-weight: 700;
        text-align: center;
        margin: 0;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.5);
    }
    
    .main-subtitle {
        color: #fecaca;
        font-size: 1.2rem;
        text-align: center;
        margin-top: 0.5rem;
        font-weight: 300;
    }
    
    /* File upload area */
    .upload-section {
        background: rgba(0, 0, 0, 0.6);
        border: 2px dashed #dc2626;
        border-radius: 15px;
        padding: 2rem;
        margin: 1rem 0;
        text-align: center;
        transition: all 0.3s ease;
    }
    
    .upload-section:hover {
        border-color: #ef4444;
        background: rgba(220, 38, 38, 0.1);
        transform: translateY(-2px);
    }
    
    /* Buttons */
    .stButton > button {
        background: linear-gradient(45deg, #dc2626, #b91c1c);
        color: white;
        border: none;
        border-radius: 10px;
        padding: 0.75rem 2rem;
        font-weight: 600;
        transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(220, 38, 38, 0.3);
    }
    
    .stButton > button:hover {
        background: linear-gradient(45deg, #b91c1c, #991b1b);
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(220, 38, 38, 0.4);
    }
    
    /* Status messages */
    .stSuccess {
        background: rgba(34, 197, 94, 0.2);
        border: 1px solid #22c55e;
        border-radius: 10px;
        color: #bbf7d0;
    }
    
    .stError {
        background: rgba(239, 68, 68, 0.2);
        border: 1px solid #ef4444;
        border-radius: 10px;
        color: #fecaca;
    }
    
    .stWarning {
        background: rgba(245, 158, 11, 0.2);
        border: 1px solid #f59e0b;
        border-radius: 10px;
        color: #fde68a;
    }
    
    .stInfo {
        background: rgba(59, 130, 246, 0.2);
        border: 1px solid #3b82f6;
        border-radius: 10px;
        color: #bfdbfe;
    }
    
    /* Metrics */
    .metric-container {
        background: rgba(0, 0, 0, 0.7);
        border: 1px solid #dc2626;
        border-radius: 15px;
        padding: 1rem;
        margin: 0.5rem 0;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.3);
    }
    
    /* Section headers */
    .section-header {
        color: #dc2626;
        font-size: 1.5rem;
        font-weight: 600;
        margin: 2rem 0 1rem 0;
        padding-bottom: 0.5rem;
        border-bottom: 2px solid #dc2626;
    }
    
    /* Analysis cards */
    .analysis-card {
        background: rgba(0, 0, 0, 0.8);
        border: 1px solid #374151;
        border-radius: 15px;
        padding: 1.5rem;
        margin: 1rem 0;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.5);
        transition: all 0.3s ease;
    }
    
    .analysis-card:hover {
        border-color: #dc2626;
        transform: translateY(-3px);
        box-shadow: 0 8px 25px rgba(220, 38, 38, 0.2);
    }
    
    /* Progress indicator */
    .progress-step {
        background: rgba(220, 38, 38, 0.2);
        border: 1px solid #dc2626;
        border-radius: 10px;
        padding: 0.5rem 1rem;
        margin: 0.5rem;
        display: inline-block;
        color: #fecaca;
        font-weight: 500;
    }
    
    /* Hide Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

# Custom header
st.markdown("""
<div class="main-header">
    <h1 class="main-title">🧠 Neural Tumor Analyzer</h1>
    <p class="main-subtitle">Advanced Brain Tumor Segmentation with Deep Learning</p>
</div>
""", unsafe_allow_html=True)

# Upload section with custom styling
st.markdown('<div class="upload-section">', unsafe_allow_html=True)
st.markdown("### 📁 Upload MRI Scan Files")
st.markdown("*Upload exactly 4 MRI files in NIfTI format (T1, T1ce, T2, FLAIR)*")

uploaded_files = st.file_uploader("", 
                                 type=['nii', 'nii.gz'], 
                                 accept_multiple_files=True,
                                 help="Drag and drop your .nii or .nii.gz files here")
st.markdown('</div>', unsafe_allow_html=True)

# Progress indicator
if uploaded_files:
    progress_html = f"""
    <div style="text-align: center; margin: 1rem 0;">
        <span class="progress-step">✓ Files Uploaded ({len(uploaded_files)}/4)</span>
    """
    if len(uploaded_files) == 4:
        progress_html += '<span class="progress-step">✓ Ready for Processing</span>'
    progress_html += "</div>"
    st.markdown(progress_html, unsafe_allow_html=True)

# Example files button with enhanced styling
col1, col2, col3 = st.columns([1, 2, 1])
with col2:
    if st.button("🎯 Use Example Files from Validation Set", use_container_width=True):
        st.info("💡 Example files would be loaded from your dataset directory")

if uploaded_files and len(uploaded_files) == 4:
    try:
        # Processing section
        st.markdown('<h2 class="section-header">🔬 Processing MRI Data</h2>', unsafe_allow_html=True)
        
        # Create temporary directory for uploaded files
        with tempfile.TemporaryDirectory() as temp_dir:
            modalities = {}
            scaler = MinMaxScaler()
            
            # Save uploaded files temporarily
            for file in uploaded_files:
                file_path = os.path.join(temp_dir, file.name)
                with open(file_path, 'wb') as f:
                    f.write(file.getbuffer())
            
            # Processing progress
            processing_cols = st.columns(4)
            
            # Load and process each modality
            for idx, file in enumerate(uploaded_files):
                file_path = os.path.join(temp_dir, file.name)
                
                if 'flair' in file.name.lower():
                    img = nib.load(file_path).get_fdata()
                    img = scaler.fit_transform(img.reshape(-1, 1)).reshape(img.shape)
                    modalities['flair'] = img[56:184, 56:184, 13:141]
                    with processing_cols[0]:
                        st.success(f"✅ FLAIR\n{file.name}")
                        
                elif 't1' in file.name.lower() and 'ce' not in file.name.lower() and 'c' not in file.name.lower():
                    img = nib.load(file_path).get_fdata()
                    img = scaler.fit_transform(img.reshape(-1, 1)).reshape(img.shape)
                    modalities['t1'] = img[56:184, 56:184, 13:141]
                    with processing_cols[1]:
                        st.success(f"✅ T1\n{file.name}")
                        
                elif 't1ce' in file.name.lower() or 't1c' in file.name.lower():
                    img = nib.load(file_path).get_fdata()
                    img = scaler.fit_transform(img.reshape(-1, 1)).reshape(img.shape)
                    modalities['t1ce'] = img[56:184, 56:184, 13:141]
                    with processing_cols[2]:
                        st.success(f"✅ T1ce\n{file.name}")
                        
                elif 't2' in file.name.lower():
                    img = nib.load(file_path).get_fdata()
                    img = scaler.fit_transform(img.reshape(-1, 1)).reshape(img.shape)
                    modalities['t2'] = img[56:184, 56:184, 13:141]
                    with processing_cols[3]:
                        st.success(f"✅ T2\n{file.name}")
            
            # Check if all modalities are present
            if len(modalities) != 4:
                missing = {'t1', 't1ce', 't2', 'flair'} - set(modalities.keys())
                st.error(f"❌ Missing modalities: {missing}")
                st.stop()
            
            # Create combined image
            combined = np.stack([modalities['t1'], modalities['t1ce'], 
                               modalities['t2'], modalities['flair']], axis=-1)
            
            st.success(f"🎯 Data prepared successfully! Combined shape: {combined.shape}")
            
            # Load model section
            st.markdown('<h2 class="section-header">🤖 AI Model Inference</h2>', unsafe_allow_html=True)
            
            with st.spinner("🔄 Loading deep learning model..."):
                model = create_model()
                try:
                    model.load_state_dict(torch.load(MODEL_SAVE_PATH, map_location=DEVICE, weights_only=True))
                    model.eval()
                    st.success("🚀 Neural network model loaded successfully!")
                except Exception as e:
                    st.error(f"❌ Error loading model: {e}")
                    st.stop()
            
            # Slice selection
            depth = combined.shape[2]
            selected_slice = depth // 2
            
            # Get the selected slice
            image_slice = combined[:, :, selected_slice, :]  # [H, W, C]
            
            # Predict
            with st.spinner("🧠 Analyzing brain scan..."):
                with torch.no_grad():
                    input_tensor = torch.tensor(image_slice, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0).to(DEVICE)
                    prediction = model(input_tensor)
                    pred_mask = prediction.argmax(dim=1).squeeze().cpu().numpy()
            
            # Results section
            st.markdown('<h2 class="section-header">📊 Segmentation Results</h2>', unsafe_allow_html=True)
            
            # Display results in columns with enhanced styling
            col1, col2, col3 = st.columns(3)
            
            # Set matplotlib style for dark theme
            plt.style.use('dark_background')
            
            with col1:
                st.markdown('<div class="analysis-card">', unsafe_allow_html=True)
                st.markdown("#### 🔍 Original MRI (T1)")
                fig, ax = plt.subplots(figsize=(6, 6), facecolor='black')
                ax.imshow(image_slice[:, :, 0], cmap='gray')
                ax.axis('off')
                ax.set_facecolor('black')
                st.pyplot(fig, use_container_width=True)
                plt.close()
                st.markdown('</div>', unsafe_allow_html=True)
            
            with col2:
                st.markdown('<div class="analysis-card">', unsafe_allow_html=True)
                st.markdown("#### 🎯 AI Segmentation")
                fig, ax = plt.subplots(figsize=(6, 6), facecolor='black')
                ax.imshow(pred_mask, cmap='hot', vmin=0, vmax=3)
                ax.axis('off')
                ax.set_facecolor('black')
                st.pyplot(fig, use_container_width=True)
                plt.close()
                st.markdown('</div>', unsafe_allow_html=True)
            
            with col3:
                st.markdown('<div class="analysis-card">', unsafe_allow_html=True)
                st.markdown("#### 🔗 Overlay Visualization")
                fig, ax = plt.subplots(figsize=(6, 6), facecolor='black')
                ax.imshow(image_slice[:, :, 0], cmap='gray')
                ax.imshow(pred_mask, alpha=0.6, cmap='hot', vmin=0, vmax=3)
                ax.axis('off')
                ax.set_facecolor('black')
                st.pyplot(fig, use_container_width=True)
                plt.close()
                st.markdown('</div>', unsafe_allow_html=True)
            
            # Detailed tumor analysis
            st.markdown('<h2 class="section-header">🧬 Tumor Sub-region Analysis</h2>', unsafe_allow_html=True)
            
            st.markdown('<div class="analysis-card">', unsafe_allow_html=True)
            fig, axes = plt.subplots(1, 3, figsize=(18, 6), facecolor='black')
            fig.patch.set_facecolor('black')

            # Enhanced tumor type definitions with red theme colors
            tumor_types = {
                1: {'name': 'Necrotic Core', 'cmap': 'Reds', 'color': '#dc2626', 'emoji': '💀'},
                2: {'name': 'Edema', 'cmap': 'Oranges', 'color': '#ea580c', 'emoji': '🌊'}, 
                3: {'name': 'Enhancing Tumor', 'cmap': 'YlOrRd', 'color': '#b91c1c', 'emoji': '🔥'}
            }

            for i, (class_idx, info) in enumerate(tumor_types.items()):
                mask = (pred_mask == class_idx).astype(float)
                
                # Set subplot background
                axes[i].set_facecolor('black')
                
                # Display original image
                axes[i].imshow(image_slice[:, :, 0], cmap='gray')
                
                # Display tumor region with enhanced styling
                if np.any(mask > 0):
                    axes[i].imshow(np.ma.masked_where(mask == 0, mask), 
                                cmap=info['cmap'], alpha=0.8, vmin=0, vmax=1)
                    # Add glow effect
                    axes[i].contour(mask, levels=[0.5], colors=[info['color']], linewidths=2, alpha=0.8)
                else:
                    # Enhanced no tumor message
                    axes[i].text(0.5, 0.5, f'{info["emoji"]}\nNo {info["name"]}\nDetected', 
                            transform=axes[i].transAxes, ha='center', va='center',
                            fontsize=14, color='white', weight='bold',
                            bbox=dict(boxstyle='round,pad=0.5', facecolor=info['color'], alpha=0.8))
                
                axes[i].set_title(f'{info["emoji"]} {info["name"]}', 
                                color='white', fontsize=14, weight='bold', pad=20)
                axes[i].axis('off')

            # Adjust spacing
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()
            st.markdown('</div>', unsafe_allow_html=True)

            # Enhanced legend
            st.markdown("""
            <div style="text-align: center; padding: 1rem; background: rgba(0,0,0,0.7); border-radius: 10px; margin: 1rem 0;">
                <strong style="color: #dc2626;">🎨 Color Legend:</strong>
                <span style="color: #dc2626; margin: 0 1rem;">💀 Red = Necrotic Core</span>
                <span style="color: #ea580c; margin: 0 1rem;">🌊 Orange = Edema</span>
                <span style="color: #b91c1c; margin: 0 1rem;">🔥 Yellow-Red = Enhancing Tumor</span>
            </div>
            """, unsafe_allow_html=True)
                            
            # Quantitative analysis with enhanced metrics
            st.markdown('<h2 class="section-header">📈 Quantitative Analysis</h2>', unsafe_allow_html=True)
            
            # Create metric cards
            col1, col2, col3 = st.columns(3)
            
            total_pixels = pred_mask.size
            for class_idx, info in tumor_types.items():
                count = np.sum(pred_mask == class_idx)
                percentage = (count / total_pixels) * 100
                
                metric_html = f"""
                <div class="metric-container">
                    <div style="text-align: center;">
                        <div style="font-size: 2rem; margin-bottom: 0.5rem;">{info['emoji']}</div>
                        <div style="color: {info['color']}; font-size: 1.2rem; font-weight: 600; margin-bottom: 0.5rem;">{info['name']}</div>
                        <div style="color: white; font-size: 2rem; font-weight: bold;">{count:,}</div>
                        <div style="color: #fecaca; font-size: 1rem;">pixels ({percentage:.1f}%)</div>
                    </div>
                </div>
                """
                
                if class_idx == 1:
                    with col1:
                        st.markdown(metric_html, unsafe_allow_html=True)
                elif class_idx == 2:
                    with col2:
                        st.markdown(metric_html, unsafe_allow_html=True)
                elif class_idx == 3:
                    with col3:
                        st.markdown(metric_html, unsafe_allow_html=True)
            
            # Summary statistics
            st.markdown('<div class="analysis-card">', unsafe_allow_html=True)
            st.markdown("#### 📊 Summary Statistics")
            
            total_tumor_pixels = np.sum(pred_mask > 0)
            tumor_percentage = (total_tumor_pixels / total_pixels) * 100
            
            summary_cols = st.columns(4)
            with summary_cols[0]:
                st.metric("🎯 Total Tumor Area", f"{total_tumor_pixels:,} px", f"{tumor_percentage:.1f}%")
            with summary_cols[1]:
                st.metric("📐 Image Dimensions", f"{pred_mask.shape[0]}×{pred_mask.shape[1]}")
            with summary_cols[2]:
                st.metric("🔍 Slice Number", f"{selected_slice}/{depth}")
            with summary_cols[3]:
                healthy_percentage = 100 - tumor_percentage
                st.metric("💚 Healthy Tissue", f"{healthy_percentage:.1f}%")
            
            st.markdown('</div>', unsafe_allow_html=True)
            
            # Success message with enhanced styling
            st.markdown("""
            <div style="
                background: linear-gradient(90deg, #059669, #047857);
                color: white;
                padding: 1.5rem;
                border-radius: 15px;
                text-align: center;
                margin: 2rem 0;
                box-shadow: 0 8px 32px rgba(5, 150, 105, 0.3);
                border: 1px solid rgba(5, 150, 105, 0.5);
            ">
                <h3 style="margin: 0; font-size: 1.5rem;">🎉 Analysis Complete!</h3>
                <p style="margin: 0.5rem 0 0 0; opacity: 0.9;">Brain tumor segmentation has been successfully performed using deep learning.</p>
            </div>
            """, unsafe_allow_html=True)
            
    except Exception as e:
        st.markdown("""
        <div style="
            background: rgba(239, 68, 68, 0.2);
            border: 1px solid #ef4444;
            border-radius: 15px;
            padding: 1.5rem;
            margin: 1rem 0;
        ">
            <h4 style="color: #fecaca; margin: 0 0 0.5rem 0;">❌ Processing Error</h4>
            <p style="color: #fecaca; margin: 0;">""" + str(e) + """</p>
        </div>
        """, unsafe_allow_html=True)
        st.exception(e)

elif uploaded_files:
    # Enhanced warning message
    st.markdown("""
    <div style="
        background: rgba(245, 158, 11, 0.2);
        border: 1px solid #f59e0b;
        border-radius: 15px;
        padding: 1.5rem;
        text-align: center;
        margin: 1rem 0;
    ">
        <h4 style="color: #fde68a; margin: 0 0 0.5rem 0;">⚠️ Incomplete Upload</h4>
        <p style="color: #fde68a; margin: 0;">Please upload exactly 4 .nii files (T1, T1ce, T2, FLAIR) to proceed with analysis.</p>
        <p style="color: #fed7aa; font-size: 0.9rem; margin: 0.5rem 0 0 0;">Currently uploaded: {len(uploaded_files)} files</p>
    </div>
    """.format(len(uploaded_files)), unsafe_allow_html=True)

# Footer
st.markdown("""
<div style="
    margin-top: 3rem;
    padding: 2rem;
    text-align: center;
    background: rgba(0, 0, 0, 0.8);
    border-radius: 15px;
    border: 1px solid #374151;
">
    <p style="color: #9ca3af; margin: 0; font-size: 0.9rem;">
        🧠 <strong style="color: #dc2626;">Neural Tumor Analyzer</strong> - Powered by Advanced Deep Learning
    </p>
    <p style="color: #6b7280; margin: 0.5rem 0 0 0; font-size: 0.8rem;">
        Accurate • Fast • Reliable Medical AI Analysis
    </p>
</div>
""", unsafe_allow_html=True)

# Reset matplotlib style
plt.style.use('default')