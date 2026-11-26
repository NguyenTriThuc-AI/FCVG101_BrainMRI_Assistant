
"""Streamlit assistant for Brain MRI visual inspection."""

import os
import io
import tempfile

import cv2
import numpy as np
import streamlit as st
import torch

from PIL import Image, ImageOps
from torchvision import transforms

from train import BrainMRI_CNN

from cv_pipeline import (
    filter_images,
    gradients_edges,
    frequency_analysis,
    harris,
    detect_features,
    match_features,
    image_metrics
)

from calibrate import calibrate
from intent_router import detect_intent


# ============================================================
# 1. STREAMLIT CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Brain MRI Visual Inspection Assistant",
    layout="wide"
)

st.title("Brain MRI Visual Inspection Assistant")

st.caption(
    "FCVG101 coursework MVP. Educational prototype only — "
    "not a medical diagnostic tool."
)

TASKS = [
    "Overview",
    "Filtering",
    "Edge detection",
    "Frequency analysis",
    "Feature detection",
    "Feature matching",
    "Classification",
    "Camera calibration"
]

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(BASE_DIR)

MODEL_PATH = os.path.join(
    PROJECT_ROOT,
    "models",
    "brain_mri_cnn_expA.pth"
)


# ============================================================
# 2. IMAGE HANDLING
# ============================================================

def decode(upload):
    """
    Decode uploaded image into OpenCV BGR format.

    Supports common image formats and HEIC if pillow-heif
    is installed and registered.
    """

    if upload is None:
        return None

    try:
        raw_data = upload.getvalue()

        if not raw_data:
            raise ValueError("Uploaded file is empty.")

        # Open image using PIL
        image = Image.open(io.BytesIO(raw_data))

        # Correct orientation using EXIF metadata
        image = ImageOps.exif_transpose(image)

        # Convert to RGB
        image = image.convert("RGB")

        # Convert PIL image to NumPy RGB
        rgb = np.array(image)

        # Convert RGB to OpenCV BGR
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

        return bgr

    except Exception as e:
        st.error(
            f"Cannot decode image '{upload.name}': {e}"
        )
        return None



DISPLAY_WIDTH = 380

def display_image(image, caption=None, width=None):
    """
    Centralized image display settings for all CV modules.
    """

    if image is None:
        st.warning("No image available.")
        return

    if not isinstance(image, np.ndarray) or image.size == 0:
        st.warning("Invalid or empty image.")
        return

    display_width = width or DISPLAY_WIDTH

    if image.ndim == 2:
        st.image(
            image,
            caption=caption,
            width=display_width
        )

    elif image.ndim == 3 and image.shape[2] == 3:
        rgb = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )

        st.image(
            rgb,
            caption=caption,
            width=display_width
        )

    else:
        st.warning("Unsupported image dimensions.")




# ============================================================
# 3. MODEL LOADING
# ============================================================

@st.cache_resource
def load_model(path):
    """
    Load the trained BrainMRI CNN model.
    """

    if not os.path.exists(path):
        return None, None

    try:
        checkpoint = torch.load(
            path,
            map_location="cpu",
            weights_only=True
        )

        classes = checkpoint["classes"]

        model = BrainMRI_CNN(len(classes))

        model.load_state_dict(
            checkpoint["state_dict"]
        )

        model.eval()

        preprocessing = transforms.Compose([
            transforms.Resize((
                checkpoint["image_size"],
                checkpoint["image_size"]
            )),
            transforms.ToTensor(),
            transforms.Normalize(
                checkpoint["mean"],
                checkpoint["std"]
            )
        ])

        return model, (classes, preprocessing)

    except Exception as e:
        st.error(f"Model loading error: {e}")
        return None, None


# ============================================================
# 4. CNN CLASSIFICATION + GRAD-CAM
# ============================================================

def classify(img):
    """
    Classify a brain MRI image and generate a Grad-CAM overlay.

    Input:
        img: OpenCV BGR NumPy array

    Returns:
        predicted class,
        confidence,
        class probabilities,
        Grad-CAM overlay in BGR format
    """

    model, info = load_model(MODEL_PATH)

    if model is None:
        return None

    if img is None or not isinstance(img, np.ndarray):
        raise ValueError("Invalid input image.")

    if img.size == 0:
        raise ValueError("Input image is empty.")

    # Convert BGR to RGB
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Convert to PIL for model preprocessing
    pil_image = Image.fromarray(rgb)

    classes, preprocessing = info

    x = preprocessing(pil_image).unsqueeze(0)

    activations = None
    gradients = None

    # Grad-CAM target layer
    layer = model.features[12]

    def forward_hook(module, inputs, output):
        nonlocal activations
        activations = output

    def backward_hook(module, grad_input, grad_output):
        nonlocal gradients
        gradients = grad_output[0]

    h1 = layer.register_forward_hook(forward_hook)

    h2 = layer.register_full_backward_hook(backward_hook)

    try:
        model.zero_grad(set_to_none=True)

        logits = model(x)

        probabilities = torch.softmax(logits, dim=1)

        predicted_index = int(
            probabilities.argmax(dim=1).item()
        )

        # Backpropagate predicted class score
        logits[0, predicted_index].backward()

    finally:
        h1.remove()
        h2.remove()

    # --------------------------------------------------------
    # Grad-CAM
    # --------------------------------------------------------

    cam_overlay = img.copy()

    if activations is not None and gradients is not None:

        weights = gradients.mean(
            dim=(2, 3),
            keepdim=True
        )

        cam = torch.relu(
            (weights * activations).sum(
                dim=1,
                keepdim=True
            )
        )[0, 0].detach().cpu().numpy()

        cam = cv2.resize(
            cam,
            (img.shape[1], img.shape[0])
        )

        cam = cam / (cam.max() + 1e-8)

        heatmap = cv2.applyColorMap(
            np.uint8(cam * 255),
            cv2.COLORMAP_JET
        )

        # OpenCV heatmap is already BGR
        cam_overlay = cv2.addWeighted(
            img,
            0.6,
            heatmap,
            0.4,
            0
        )

    predicted_class = classes[predicted_index]

    confidence = float(
        probabilities[0, predicted_index].item()
    )

    class_probabilities = {
        classes[i]: float(probabilities[0, i].item())
        for i in range(len(classes))
    }

    return (
        predicted_class,
        confidence,
        class_probabilities,
        cam_overlay
    )


# ============================================================
# 5. USER REQUEST / INTENT ROUTING
# ============================================================

request = st.text_input(
    "Describe what you want to do "
    '(e.g., "detect edges", "classify this MRI", "match two images")'
)

mode = st.selectbox(
    "Task mode",
    TASKS,
    index=0
)

selected = (
    detect_intent(request)
    if mode == "Overview" and request.strip()
    else mode
)

st.info(
    f"Assistant route: **{selected}**"
    + (
        " (detected from your request)"
        if mode == "Overview" and request.strip()
        else ""
    )
)


# ============================================================
# 6. CAMERA CALIBRATION
# ============================================================

if selected == "Camera calibration":

    st.markdown(
        "**Checkerboard calibration** — upload several photos "
        "of the printed 6 × 9 inner-corner pattern "
        "(20 mm squares), taken at varied orientations and distances."
    )

    cal_uploads = st.file_uploader(
        "Checkerboard calibration images",
        type=["jpg", "jpeg", "png", "bmp", "heic", "heif"],
        accept_multiple_files=True
    )

    if len(cal_uploads) < 3:
        st.info("Upload at least 3 checkerboard images.")

    if st.button(
        "Run calibration",
        disabled=(len(cal_uploads) < 3)
    ):

        try:
            with tempfile.TemporaryDirectory() as tmp:

                for index, uploaded_file in enumerate(cal_uploads):

                    # Preserve original bytes.
                    # HEIC files renamed as JPG are also handled
                    # when pillow-heif is installed.
                    extension = os.path.splitext(
                        uploaded_file.name
                    )[1].lower()

                    if not extension:
                        extension = ".jpg"

                    filename = f"calibration_{index}{extension}"

                    output_path = os.path.join(
                        tmp,
                        filename
                    )

                    with open(output_path, "wb") as f:
                        f.write(uploaded_file.getvalue())

                os.makedirs(
                    "outputs/calibration",
                    exist_ok=True
                )

                result = calibrate(
                    tmp,
                    pattern=(6, 9),
                    square_size_m=0.02,
                    output_json=(
                        "outputs/calibration/"
                        "calibration_results.json"
                    )
                )

                st.success(
                    "Calibration completed. "
                    f"RMS reprojection error: "
                    f"{result['rms_reprojection_error']:.4f} pixels"
                )

                st.subheader("Calibration parameters")

                st.json({
                    "camera_matrix": result["camera_matrix"],
                    "distortion_coefficients": (
                        result["distortion_coefficients"]
                    ),
                    "image_size": result["image_size"],
                    "rms_reprojection_error": (
                        result["rms_reprojection_error"]
                    )
                })

                comparison = result.get(
                    "undistortion_comparison"
                )

                if comparison and os.path.exists(comparison):

                    st.subheader(
                        "Original vs Undistorted"
                    )

                    st.image(
                        comparison,
                        caption="Original and undistorted comparison",
                        use_container_width=True
                    )

                st.success(
                    "Calibration results saved successfully."
                )

        except Exception as e:
            st.error(f"Calibration failed: {e}")


# ============================================================
# 7. IMAGE PROCESSING MODULES
# ============================================================

else:

    upload = st.file_uploader(
        "Upload an image",
        type=["jpg", "jpeg", "png", "bmp", "heic", "heif"]
    )

    if upload:

        image = decode(upload)

        if image is None:
            st.stop()

        # ----------------------------------------------------
        # OVERVIEW
        # ----------------------------------------------------

        if selected == "Overview":

            st.subheader("Image Overview")

            c1, c2 = st.columns([2, 1])

            with c1:
                display_image(
                    image,
                    caption="Uploaded image"
                )

            with c2:
                st.markdown("**Image metrics**")
                st.json(image_metrics(image))

        # ----------------------------------------------------
        # FILTERING
        # ----------------------------------------------------

        elif selected == "Filtering":

            st.subheader("Image Filtering Comparison")

            outputs = list(filter_images(image).items())

            for start in range(0, len(outputs), 4):

                cols = st.columns(4, gap="medium")

                for col, (name, output) in zip(
                    cols,
                    outputs[start:start + 4]
                ):
                    with col:
                        st.markdown(f"**{name}**")
                        display_image(output, width=240)

        # ----------------------------------------------------
        # EDGE DETECTION
        # ----------------------------------------------------

        elif selected == "Edge detection":

            st.subheader("Gradient-based Edge Detection")

            outputs = list(gradients_edges(image).items())

            for start in range(0, len(outputs), 4):

                cols = st.columns(4, gap="medium")

                for col, (name, output) in zip(
                    cols,
                    outputs[start:start + 4]
                ):
                    with col:
                        st.markdown(f"**{name}**")
                        display_image(output, width=240)

        # ----------------------------------------------------
        # FREQUENCY ANALYSIS
        # ----------------------------------------------------

        elif selected == "Frequency analysis":

            st.subheader("Frequency Domain Analysis")

            outputs = frequency_analysis(image)

            a, b = st.columns(2)

            with a:
                display_image(
                    outputs["FFT magnitude"],
                    caption="FFT magnitude",
                )

            with b:
                display_image(
                    outputs["Low-pass filtered"],
                    caption="Low-pass filtered result"

                )

        # ----------------------------------------------------
        # FEATURE DETECTION
        # ----------------------------------------------------

        elif selected == "Feature detection":

            st.subheader("Feature Detection")

            method = st.selectbox(
                "Feature detector",
                ["ORB", "SIFT"]
            )

            output, keypoints, descriptors, detector = (
                detect_features(image, method)
            )

            display_image(
                output,
                caption=f"{method} keypoints: {len(keypoints)}"
            )

            st.subheader("Harris Corner Detection")

            harris_output, corner_count = harris(image)

            display_image(
                harris_output,
                caption=f"Harris corners: {corner_count}"
            )

        # ----------------------------------------------------
        # FEATURE MATCHING
        # ----------------------------------------------------

        elif selected == "Feature matching":

            st.subheader("Feature Matching")

            second_upload = st.file_uploader(
                "Upload second image/view",
                type=[
                    "jpg", "jpeg", "png", "bmp",
                    "heic", "heif"
                ],
                key="second_image"
            )

            method = st.selectbox(
                "Feature matcher",
                ["ORB", "SIFT"]
            )

            if second_upload:

                image2 = decode(second_upload)

                if image2 is not None:

                    visualisation, count = match_features(
                        image,
                        image2,
                        method
                    )

                    if visualisation is not None:

                        display_image(
                            visualisation,
                            caption=f"Ratio-test matches: {count}"
                        )

                    else:
                        st.warning(
                            "Not enough descriptors to match."
                        )

        # ----------------------------------------------------
        # CNN CLASSIFICATION
        # ----------------------------------------------------

        elif selected == "Classification":

            st.subheader("Brain MRI Classification")

            result = classify(image)

            if result is None:

                st.warning(
                    "Model file is missing or could not be loaded. "
                    "Check models/brain_mri_cnn_expA.pth."
                )

            else:

                label, confidence, probs, overlay = result

                names = {
                    "notumor": "No tumour",
                    "glioma": "Glioma",
                    "meningioma": "Meningioma",
                    "pituitary": "Pituitary"
                }

                st.metric(
                    "Predicted class",
                    names.get(label, label),
                    f"{confidence:.1%} confidence"
                )

                st.subheader("Class probabilities")

                probability_data = {
                    names.get(k, k): v
                    for k, v in probs.items()
                }

                st.bar_chart(probability_data)

                a, b = st.columns(2)

                with a:
                    display_image(
                        image,
                        caption="Original MRI"
                    )

                with b:
                    display_image(
                        overlay,
                        caption="Grad-CAM-style activation overlay"
                    )

                st.warning(
                    "Educational classification only. "
                    "This model is not intended for medical diagnosis "
                    "or clinical decisions."
                )

    else:

        st.info(
            "Upload an image to run the selected module."
        )
