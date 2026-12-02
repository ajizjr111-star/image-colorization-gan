
import streamlit as st
import torch
import cv2
import numpy as np
import io
import importlib
import model as model_module

from PIL import Image, ImageFilter
from huggingface_hub import hf_hub_download


# ---------------- CONFIGURATION ----------------

st.set_page_config(
    page_title="AI Image Colorization Using GAN",
    page_icon="🎨",
    layout="wide"
)

REPO_ID = "theajiz/image-colorization-gan"
MODEL_FILENAME = "colorization_generator.pth"

IMAGE_SIZE = 128
COLOR_STRENGTH = 0.70


# ---------------- RELOAD MODEL MODULE ----------------

importlib.reload(model_module)


# ---------------- LOAD TRAINED GAN ----------------

def load_generator():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    # Display which model.py is being loaded
    st.write("Model file:", model_module.__file__)

    # Create generator using freshly loaded module
    generator = model_module.ImprovedUNetGenerator().to(device)

    # Download trained generator weights
    model_path = hf_hub_download(
        repo_id=REPO_ID,
        filename=MODEL_FILENAME
    )

    state_dict = torch.load(
        model_path,
        map_location=device,
        weights_only=True
    )

    # Compare checkpoint and model architecture
    model_keys = set(generator.state_dict().keys())
    checkpoint_keys = set(state_dict.keys())

    missing_keys = sorted(model_keys - checkpoint_keys)
    unexpected_keys = sorted(checkpoint_keys - model_keys)

    if missing_keys or unexpected_keys:

        raise RuntimeError(
            "Model architecture and checkpoint do not match.\n"
            f"Missing keys: {missing_keys}\n"
            f"Unexpected keys: {unexpected_keys}"
        )

    # Load trained weights
    generator.load_state_dict(
        state_dict,
        strict=True
    )

    generator.eval()

    return generator, device


# ---------------- PNG DOWNLOAD HELPER ----------------

def png_bytes(array):

    buffer = io.BytesIO()

    Image.fromarray(array).save(
        buffer,
        format="PNG"
    )

    return buffer.getvalue()


# ---------------- IMAGE COLORIZATION ----------------

def colorize_image(image, generator, device):

    rgb = np.array(
        image.convert("RGB")
    )

    lab = cv2.cvtColor(
        rgb,
        cv2.COLOR_RGB2LAB
    )

    L = lab[:, :, 0]

    original_height, original_width = L.shape

    # Preserve original aspect ratio
    scale = min(
        IMAGE_SIZE / original_width,
        IMAGE_SIZE / original_height
    )

    new_width = max(
        1,
        round(original_width * scale)
    )

    new_height = max(
        1,
        round(original_height * scale)
    )

    resized_L = cv2.resize(
        L,
        (new_width, new_height),
        interpolation=cv2.INTER_AREA
    )

    # Create neutral padded input
    input_L = np.zeros(
        (IMAGE_SIZE, IMAGE_SIZE),
        dtype=np.float32
    )

    top = (IMAGE_SIZE - new_height) // 2
    left = (IMAGE_SIZE - new_width) // 2

    input_L[
        top:top + new_height,
        left:left + new_width
    ] = resized_L.astype(np.float32)

    # Normalize L channel
    input_L = (input_L / 127.5) - 1.0

    input_tensor = torch.from_numpy(
        input_L
    ).unsqueeze(0).unsqueeze(0).to(device)

    # Generate AB channels
    with torch.no_grad():

        predicted_AB = generator(input_tensor)

    predicted_AB = (
        predicted_AB.squeeze(0)
        .cpu()
        .numpy()
    )

    # Remove padding
    predicted_AB = predicted_AB[
        :,
        top:top + new_height,
        left:left + new_width
    ]

    predicted_AB = np.transpose(
        predicted_AB,
        (1, 2, 0)
    )

    # Resize AB to original dimensions
    predicted_AB = cv2.resize(
        predicted_AB,
        (original_width, original_height),
        interpolation=cv2.INTER_CUBIC
    )

    # Denormalize AB channels
    predicted_AB = (
        predicted_AB * 128.0 + 128.0
    )

    original_AB = lab[:, :, 1:3].astype(
        np.float32
    )

    # Blend predicted colors
    blended_AB = (
        COLOR_STRENGTH * predicted_AB
        + (1.0 - COLOR_STRENGTH) * original_AB
    )

    blended_AB = np.clip(
        blended_AB,
        0,
        255
    )

    # Reconstruct LAB image
    output_LAB = np.zeros_like(lab)

    output_LAB[:, :, 0] = L

    output_LAB[:, :, 1:3] = (
        blended_AB.astype(np.uint8)
    )

    # Convert LAB to RGB
    colorized = cv2.cvtColor(
        output_LAB,
        cv2.COLOR_LAB2RGB
    )

    # Sharpen output
    sharpened = Image.fromarray(
        colorized
    ).filter(
        ImageFilter.UnsharpMask(
            radius=1.2,
            percent=120,
            threshold=3
        )
    )

    return colorized, np.array(sharpened)


# ---------------- STREAMLIT INTERFACE ----------------

st.title("🎨 AI Image Colorization Using GAN")

st.markdown(
    """
    ### Bring black-and-white images back to life!

    Upload an image and let our trained Improved U-Net GAN
    generate colors automatically.
    """
)

st.divider()

uploaded_file = st.file_uploader(
    "Upload your image",
    type=["jpg", "jpeg", "png", "webp"]
)


if uploaded_file is not None:

    original = Image.open(
        uploaded_file
    ).convert("RGB")

    st.subheader("Original Image")

    st.image(
        original,
        use_container_width=True
    )

    if st.button(
        "✨ Colorize Image",
        type="primary"
    ):

        try:

            with st.spinner(
                "Loading GAN model and generating colors..."
            ):

                generator, device = load_generator()

                colorized, sharpened = colorize_image(
                    original,
                    generator,
                    device
                )

            st.success(
                "Image colorized successfully!"
            )

            col1, col2 = st.columns(2)

            with col1:

                st.subheader("AI Colorized Image")

                st.image(
                    colorized,
                    use_container_width=True
                )

                st.download_button(
                    "⬇️ Download Colorized Image",
                    data=png_bytes(colorized),
                    file_name="colorized.png",
                    mime="image/png"
                )

            with col2:

                st.subheader("Sharpened Image")

                st.image(
                    sharpened,
                    use_container_width=True
                )

                st.download_button(
                    "⬇️ Download Sharpened Image",
                    data=png_bytes(sharpened),
                    file_name="colorized_sharpened.png",
                    mime="image/png"
                )

        except Exception as error:

            st.error(
                f"Colorization failed: {error}"
            )

            st.exception(error)
