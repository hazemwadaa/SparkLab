
import streamlit as st
from ultralytics import YOLO
from PIL import Image
import tempfile
import os

# 1. Advanced Page Configuration
st.set_page_config(
    page_title="Spark Lab | AI Defense System",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 2. Custom CSS for Professional Look
st.markdown("""
    <style>
    .main { background-color: #0e1117; color: white; }
    .stMetric { background-color: #1e2130; padding: 15px; border-radius: 10px; border: 1px solid #3e445e; }
    .stAlert { border-radius: 10px; }
    .sidebar .sidebar-content { background-image: linear-gradient(#2e3141,#0e1117); }
    </style>
    """, unsafe_allow_html=True)

# 3. Sidebar - Control Center
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/2092/2092663.png", width=80)
    st.title("🛡️ Control Center")
    st.markdown("---")
    
    # Sensitivity Control (The Fix for your issue)
    st.subheader("⚙️ Settings")
    conf_level = st.slider("Detection Sensitivity", 0.05, 1.0, 0.20, help="Lower this if the model misses weapons.")
    st.info("💡 Tip: Set to 0.15 or 0.20 for best results with small objects.")
    
    st.markdown("---")
    st.subheader("📊 System Performance")
    st.metric(label="Overall mAP50", value="93.1%")
    st.metric(label="Inference Speed", value="~25ms", delta="Fast")
    
    st.success("✅ Model: YOLOv8m (Optimized)")
    st.caption("Spark Lab Security Solution © 2026")

# 4. Main Header
st.title("🛡️ Smart AI Weapon Detection System")
st.markdown("##### Empowering Safety through Precision Computer Vision")

# 5. Model Loader
model_path = '/content/drive/MyDrive/Spark_Final_Success/weapon_detection_v3/weights/best.pt'
if not os.path.exists(model_path): model_path = 'best.pt'

@st.cache_resource
def load_yolo():
    return YOLO(model_path)

try:
    model = load_yolo()
except Exception as e:
    st.error("❌ Model not found! Please check 'best.pt' path.")
    st.stop()

# 6. Detection Interface
tab1, tab2 = st.tabs(["🎯 Image Analysis", "🎞️ Video Scanning"])

with tab1:
    st.markdown("### 📸 Scan Image")
    up_img = st.file_uploader("Upload an image for a security check...", type=['jpg', 'jpeg', 'png'], key="img_up")
    
    if up_img:
        img = Image.open(up_img)
        with st.spinner('AI is analyzing the scene...'):
            results = model.predict(img, conf=conf_level)
            
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("#### Original")
            st.image(img, use_container_width=True)
        with col2:
            st.markdown("#### AI Vision Result")
            res_img = results[0].plot()
            st.image(res_img, use_container_width=True)
            
        # Summary Report
        count = len(results[0].boxes)
        if count > 0:
            st.error(f"🚨 THREAT ALERT: {count} weapon(s) detected in the frame!")
            for box in results[0].boxes:
                label = model.names[int(box.cls[0])]
                conf = float(box.conf[0])
                st.write(f"- Found **{label}** (Confidence: {conf:.2%})")
            st.balloons()
        else:
            st.success("🟢 SCAN CLEAR: No suspicious objects identified.")

with tab2:
    st.markdown("### 🎥 Scan Video")
    up_vid = st.file_uploader("Upload video file...", type=['mp4', 'mov', 'avi'], key="vid_up")
    
    if up_vid:
        tfile = tempfile.NamedTemporaryFile(delete=False)
        tfile.write(up_vid.read())
        st.video(up_vid)
        
        if st.button("🚀 Start Deep Video Scan"):
            with st.spinner('Processing video... this may take a moment.'):
                # Save processed video
                results = model.predict(source=tfile.name, conf=conf_level, save=True)
                st.success("✅ Video Scan Complete! Result saved in Colab files.")
                st.info("Check: runs/detect/predict/ for the output video.")
