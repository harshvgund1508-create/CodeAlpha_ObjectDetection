import streamlit as st
from ultralytics import YOLO
from PIL import Image
import numpy as np

st.set_page_config(page_title="AI Object Detection", layout="wide")

st.title("🚀 AI Object Detection using YOLOv8")
st.write("Upload an image to detect objects.")

# Load YOLO model
model = YOLO("yolov8n.pt")

uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(image, caption="Uploaded Image", use_container_width=True)

    img = np.array(image)

    # Detect
    results = model.predict(img, conf=0.25)

    # Draw detections
    result_img = results[0].plot()

    st.subheader("Detected Objects")
    st.image(result_img, use_container_width=True)

    boxes = results[0].boxes

    if boxes is not None and len(boxes) > 0:

        names = []

        for box in boxes:
            cls = int(box.cls[0])
            names.append(model.names[cls])

        st.success(f"Objects Detected: {len(names)}")

        st.write("### Detected Classes")
        st.write(", ".join(names))

    else:

        st.error("No objects detected.")