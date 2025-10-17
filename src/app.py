import streamlit as st
from ultralytics import YOLO
from PIL import Image
import cv2
import tempfile

# Title
st.title("🚗 Vehicle Detection App using YOLOv8")

# Load the trained model
MODEL_PATH = "runs/detect/train9/weights/best.pt"  # update if your folder name differs
model = YOLO(MODEL_PATH)

st.sidebar.header("Upload Options")
option = st.sidebar.radio("Choose input type:", ["Image", "Video", "Webcam"])

if option == "Image":
    uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])
    if uploaded_file is not None:
        img = Image.open(uploaded_file)
        st.image(img, caption="Uploaded Image", use_container_width=True)

        if st.button("Detect Vehicles"):
            results = model.predict(source=img, conf=0.5)
            result_img = results[0].plot()
            st.image(result_img, caption="Detected Vehicles", use_container_width=True)

elif option == "Video":
    uploaded_video = st.file_uploader("Upload a video", type=["mp4", "mov", "avi"])
    if uploaded_video is not None:
        tfile = tempfile.NamedTemporaryFile(delete=False)
        tfile.write(uploaded_video.read())

        st.video(tfile.name)

        if st.button("Detect Vehicles in Video"):
            results = model.predict(source=tfile.name, save=True)
            st.success("✅ Detection complete! Check runs/detect/predict directory.")

elif option == "Webcam":
    st.write("Click the button to start real-time detection (requires webcam access).")
    if st.button("Start Webcam"):
        st.info("Press 'q' in the video window to quit.")
        model.predict(source=0, show=True)
