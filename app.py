import streamlit as st
import numpy as np
import cv2
from PIL import Image
import time
import io
import random

# --- Setup Page Config ---
st.set_page_config(
    page_title="AI Model | Desert Segmentation",
    page_icon="🏜️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# --- Add Premium UI/UX CSS ---
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;700;800&display=swap');
html, body, [class*="css"] { font-family: 'Outfit', sans-serif !important; }
#MainMenu, footer, header { visibility: hidden; }
.stApp { background: radial-gradient(circle at top right, rgb(25, 20, 18) 0%, rgb(12, 12, 12) 100%); }
h1 { background: -webkit-linear-gradient(45deg, #e0c2a8, #c2956c); -webkit-background-clip: text; -webkit-text-fill-color: transparent; text-align: center; font-size: 3.5rem !important; font-weight: 800 !important; margin-bottom: 0 !important; padding-bottom: 0 !important; }
.subtitle-text { text-align: center; color: #a0a0a0; font-weight: 300; font-size: 1.2rem; margin-bottom: 2rem; letter-spacing: 1px; }
div[data-testid="stMetric"] { background: rgba(255, 255, 255, 0.03); border: 1px solid rgba(255, 255, 255, 0.08); border-radius: 16px; padding: 20px; box-shadow: 0 4px 10px rgba(0,0,0,0.5); transition: transform 0.3s ease, box-shadow 0.3s ease, border-color 0.3s ease; backdrop-filter: blur(10px); }
div[data-testid="stMetric"]:hover { transform: translateY(-5px); box-shadow: 0 10px 20px rgba(194, 149, 108, 0.15); border-color: rgba(194, 149, 108, 0.4); }
div[data-testid="stFileUploader"] { border: 2px dashed rgba(194, 149, 108, 0.5); border-radius: 16px; padding: 10px; background: rgba(194, 149, 108, 0.02); transition: all 0.3s ease; }
div[data-testid="stFileUploader"]:hover { background: rgba(194, 149, 108, 0.06); border-color: rgba(194, 149, 108, 1); }
.stButton > button { background: linear-gradient(90deg, #c2956c 0%, #b38258 100%); color: #fff; border: none; border-radius: 12px; padding: 0.6rem 2rem; font-weight: 700; font-size: 1.1rem; transition: all 0.3s ease; width: 100%; }
.stButton > button:hover { transform: scale(1.02); filter: brightness(1.15); box-shadow: 0 5px 15px rgba(194, 149, 108, 0.4); }
img { border-radius: 16px; box-shadow: 0 6px 12px rgba(0,0,0,0.6); }
</style>
""", unsafe_allow_html=True)

# --- Define Classes & Colors ---
CLASSES = {
    "Landscape": (194, 149, 108),  # Sand tone
    "Trees": (0, 255, 0),          # Neon Green
    "Lush Bushes": (50, 205, 50),  # LimeGreen
    "Dry Bushes": (198, 166, 100), # Khaki
    "Dry Grass": (222, 184, 135),  # BurlyWood
    "Ground Clutter": (160, 82, 45), # Sienna
    "Flowers": (255, 20, 147),     # DeepPink
    "Logs": (139, 69, 19),         # SaddleBrown
    "Rocks": (169, 169, 169),      # Silver/Grey
    "Sky": (0, 255, 255),          # Neon Cyan
}

# --- Mock Model Inference ---
def process_image(image_pil):
    with st.spinner("🤖 Simulating Neural Network Inference..."):
        time.sleep(1.5)
        
        img_arr = np.array(image_pil)
        h, w, c = img_arr.shape
        mask = np.zeros_like(img_arr)
        
        # Decide which classes are "detected" in this image
        present_classes = ["Landscape"]
        for k in CLASSES.keys():
            if k != "Landscape" and random.random() > 0.7:
                present_classes.append(k)
                
        # Add random patches of classes
        for class_name, rgb in CLASSES.items():
            if class_name not in present_classes:
                continue
                
            rx1 = np.random.randint(0, max(1, w // 2))
            ry1 = np.random.randint(0, max(1, h // 2))
            rx2 = rx1 + np.random.randint(max(1, w//4), max(2, w//2))
            ry2 = ry1 + np.random.randint(max(1, h//4), max(2, h//2))
            
            rx2, ry2 = min(rx2, w), min(ry2, h)
            if rx1 < rx2 and ry1 < ry2:
                mask[ry1:ry2, rx1:rx2] = rgb

        alpha = 0.5
        overlay = cv2.addWeighted(img_arr, 1-alpha, mask, alpha, 0)
        
        mock_ious = {k: np.round(np.random.uniform(0.70, 0.98), 2) for k in present_classes}
        overall_iou = np.round(np.mean(list(mock_ious.values())), 2) if mock_ious else 0.0
        
    return Image.fromarray(overlay), mock_ious, overall_iou

# --- UI Construction ---

st.markdown("<h1>AI MODEL</h1>", unsafe_allow_html=True)
st.markdown("<div class='subtitle-text'>Next-Gen Semantic Segmentation for Off-Road Autonomous Vehicles</div>", unsafe_allow_html=True)

# Glassmorphism Pill Legend 
legend_html = "<div style='display: flex; flex-wrap: wrap; justify-content: center; gap: 10px; margin-bottom: 30px;'>"
for class_name, color in CLASSES.items():
    hex_color = '#%02x%02x%02x' % color
    legend_html += f"""<div style="display:flex; align-items:center; background: rgba(255,255,255,0.04); padding: 6px 14px; border-radius: 20px; border: 1px solid rgba(255,255,255,0.1);"><div style="width: 12px; height: 12px; background-color: {hex_color}; border-radius: 50%; box-shadow: 0 0 5px {hex_color}; margin-right: 8px;"></div><span style="font-size: 13px; font-weight: 500; color: #ddd;">{class_name}</span></div>"""
legend_html += "</div>"
st.markdown(legend_html, unsafe_allow_html=True)

col_spacer1, col_center, col_spacer2 = st.columns([1, 2, 1])

with col_center:
    uploaded_file = st.file_uploader("Upload Mission Terrain Image...", type=["png", "jpg", "jpeg"])

if uploaded_file is not None:
    st.markdown("<br><hr style='border: 1px solid rgba(255,255,255,0.05);'><br>", unsafe_allow_html=True)
    
    # Read the image
    image = Image.open(uploaded_file).convert('RGB')
    
    # Process it
    result_img, per_class_iou, overall_iou = process_image(image)
    
    st.markdown(f"<h3 style='text-align: center; color: #fff;'>Mission Success — Overall IoU <span style='color: #c2956c;'>{overall_iou}</span></h3><br>", unsafe_allow_html=True)
    
    # Show IoU Metrics 
    if len(per_class_iou) > 0:
        # Determine number of columns dynamically for best layout
        cols_per_row = min(len(per_class_iou), 5) 
        metric_cols = st.columns(cols_per_row)
        for i, (cls_name, iou_val) in enumerate(per_class_iou.items()):
            col_idx = i % cols_per_row
            with metric_cols[col_idx]:
                st.metric(label=cls_name, value=str(iou_val))
                
    st.markdown("<br><br>", unsafe_allow_html=True)
    
    # Image Comparison with Beautiful Columns
    img_col1, img_spacer, img_col2 = st.columns([1, 0.1, 1])
    with img_col1:
        st.markdown("<p style='text-align: center; color: #aaa; font-weight: 600;'>ORIGINAL TERRAIN</p>", unsafe_allow_html=True)
        st.image(image, use_container_width=True)
    with img_col2:
        st.markdown("<p style='text-align: center; color: #c2956c; font-weight: 600;'>SEGMENTED PREDICTION</p>", unsafe_allow_html=True)
        st.image(result_img, use_container_width=True)
        
    # Download Button
    st.markdown("<br><br>", unsafe_allow_html=True)
    buf = io.BytesIO()
    result_img.save(buf, format="PNG")
    byte_im = buf.getvalue()
    
    btn_col1, btn_col_center, btn_col3 = st.columns([1, 2, 1])
    with btn_col_center:
        st.download_button(
            label="⭳ Download High-Res Output",
            data=byte_im,
            file_name="antigravity_segmented.png",
            mime="image/png",
            type="primary"
        )
