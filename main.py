
import streamlit as st
from ultralytics import YOLO
from pathlib import Path
from PIL import Image
import numpy as np

st.set_page_config(
    page_title="YOLO Object Detection",
    page_icon="🔍",
    layout="centered"
)

st.title("YOLO Object Detection")
st.write("Upload an image to detect objects using YOLOv8 Nano.")

# Load model
@st.cache_resource
def load_model():
    model_path = Path(__file__).parent / "yolov8n.pt"
    return YOLO(str(model_path))

try:
    model = load_model()
except Exception as e:
    st.error(f"Model loading failed: {e}")
    st.stop()

# Image upload
uploaded_file = st.file_uploader(
    "Upload your image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.subheader("Original Image")
    st.image(image, use_container_width=True)

    if st.button("Detect Objects", type="primary"):

        with st.spinner("Detecting objects..."):

            results = model.predict(
                source=np.array(image),
                imgsz=320,
                conf=0.35,
                device="cpu",
                max_det=20,
                verbose=False
            )

            result = results[0]

            # Convert detected image to RGB
            detected_image = result.plot()
            detected_image = detected_image[:, :, ::-1]

        st.success("Object Detection Completed!")

        st.subheader("Detected Image")
        st.image(detected_image, use_container_width=True)

        st.subheader("Detection Results")

        if result.boxes is not None and len(result.boxes) > 0:

            for box in result.boxes:
                class_id = int(box.cls[0])
                confidence = float(box.conf[0])
                object_name = model.names[class_id]

                st.write(
                    f"**{object_name}** - Confidence: {confidence:.2%}"
                )

        else:
            st.info("No objects detected.")

        # Download result
        output_image = Image.fromarray(detected_image)

        from io import BytesIO

        buffer = BytesIO()
        output_image.save(buffer, format="JPEG")

        st.download_button(
            label="Download Detected Image",
            data=buffer.getvalue(),
            file_name="detected_image.jpg",
            mime="image/jpeg"
        )
else:
    st.info("Please upload an image to get started.")
