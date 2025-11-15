import streamlit as st
import insightface
from insightface.app import FaceAnalysis
import cv2
import numpy as np
from PIL import Image
import io

# Page config
st.set_page_config(page_title="AQUAFace-Lite Face Verification", page_icon="👤", layout="centered")

# Title
st.title("👤 AQUAFace-Lite: Face Verification System")
st.markdown("### Compare two faces to verify if they belong to the same person")
st.markdown("---")

# Initialize the model (cached so it only loads once)
@st.cache_resource
def load_model():
    app = FaceAnalysis(name='buffalo_l', providers=['CPUExecutionProvider'])
    app.prepare(ctx_id=-1, det_size=(640, 640))
    return app

app = load_model()

# Function to compare faces
def compare_faces(img1, img2):
    # Convert PIL images to OpenCV format
    img1_cv = cv2.cvtColor(np.array(img1), cv2.COLOR_RGB2BGR)
    img2_cv = cv2.cvtColor(np.array(img2), cv2.COLOR_RGB2BGR)
    
    # Detect faces
    faces1 = app.get(img1_cv)
    faces2 = app.get(img2_cv)
    
    if len(faces1) == 0:
        return None, "❌ No face detected in first image"
    if len(faces2) == 0:
        return None, "❌ No face detected in second image"
    
    # Get embeddings
    emb1 = faces1[0].embedding
    emb2 = faces2[0].embedding
    
    # Calculate cosine similarity
    similarity = np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2))
    
    return similarity, None

# Create two columns for image upload
col1, col2 = st.columns(2)

with col1:
    st.subheader("Image 1")
    img1_file = st.file_uploader("Upload first image", type=['jpg', 'jpeg', 'png'], key="img1")
    if img1_file:
        img1 = Image.open(img1_file)
        st.image(img1, caption="First Image", use_container_width=True)

with col2:
    st.subheader("Image 2")
    img2_file = st.file_uploader("Upload second image", type=['jpg', 'jpeg', 'png'], key="img2")
    if img2_file:
        img2 = Image.open(img2_file)
        st.image(img2, caption="Second Image", use_container_width=True)

# Compare button
if st.button("🔍 Compare Faces", type="primary", use_container_width=True):
    if img1_file is None or img2_file is None:
        st.error("⚠ Please upload both images first!")
    else:
        with st.spinner("Analyzing faces..."):
            similarity, error = compare_faces(img1, img2)
            
            if error:
                st.error(error)
            else:
                st.markdown("---")
                st.subheader("📊 Results")
                
                # Display similarity score
                st.metric("Similarity Score", f"{similarity:.2%}")
                
                # Threshold for same person (0.4 is standard for ArcFace)
                threshold = 0.4
                
                if similarity > threshold:
                    st.success(f"✅ *SAME PERSON* (Confidence: {similarity:.2%})")
                    st.balloons()
                else:
                    st.error(f"❌ *DIFFERENT PEOPLE* (Confidence: {(1-similarity):.2%})")
                
                # Show technical details in expander
                with st.expander("📋 Technical Details"):
                    st.write(f"*Model:* InsightFace ArcFace (buffalo_l)")
                    st.write(f"*Embedding Size:* 512 dimensions")
                    st.write(f"*Similarity Threshold:* {threshold}")
                    st.write(f"*Cosine Similarity:* {similarity:.4f}")

# Footer
st.markdown("---")
st.markdown("*Built with InsightFace ArcFace Model* | Streamlit Deployment")
