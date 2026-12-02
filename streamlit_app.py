
import streamlit as st
import torch
import cv2
import numpy as np
import io
import hashlib

import model as model_module

from PIL import Image, ImageFilter
from huggingface_hub import hf_hub_download


# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="ColorizeAI | AI Image Colorization",
    page_icon="🎨",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# ==================================================
# 2. PROJECT CONFIGURATION
# ==================================================

REPO_ID = "theajiz/image-colorization-gan"
MODEL_FILENAME = "colorization_generator.pth"

IMAGE_SIZE = 128
COLOR_STRENGTH = 0.70


# ==================================================
# 3. CUSTOM CSS
# ==================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Outfit:wght@400;500;600;700;800&display=swap');

.stApp {
    background:
        radial-gradient(ellipse at 15% 5%, #25134b 0%, transparent 38%),
        radial-gradient(ellipse at 90% 35%, #171b46 0%, transparent 35%),
        #090a16;
    color: #f5f3ff;
    font-family: 'DM Sans', sans-serif;
}

.block-container {
    max-width: 1200px;
    padding-top: 1.5rem;
    padding-bottom: 4rem;
}

header[data-testid="stHeader"] {
    background: transparent;
}

#MainMenu, footer {
    visibility: hidden;
}

h1, h2, h3 {
    font-family: 'Outfit', sans-serif !important;
    color: #ffffff;
}

.stButton > button {
    background: linear-gradient(100deg, #7c3aed, #a855f7);
    color: white;
    border: none;
    border-radius: 12px;
    min-height: 48px;
    font-weight: 700;
    transition: 0.25s ease;
}

.stButton > button:hover {
    background: linear-gradient(100deg, #9333ea, #c084fc);
    box-shadow: 0 0 25px #8b5cf655;
    transform: translateY(-2px);
}

.stDownloadButton > button {
    background: #211a39;
    color: #e9ddff;
    border: 1px solid #7544c7;
    border-radius: 10px;
    font-weight: 600;
    width: 100%;
}

.stDownloadButton > button:hover {
    background: #38215e;
    color: white;
    border-color: #a78bfa;
}

section[data-testid="stFileUploader"] {
    background: #15152a;
    border: 1px dashed #8b5cf6;
    border-radius: 18px;
    padding: 20px;
}

section[data-testid="stFileUploader"] label {
    color: #e9ddff !important;
}

section[data-testid="stFileUploader"] button {
    background: #7c3aed !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
}

.stImage img {
    border-radius: 15px;
}

div[data-testid="stVerticalBlockBorderWrapper"] {
    background: linear-gradient(145deg, #19172d, #111426);
    border: 1px solid #8b5cf655;
    border-radius: 18px;
}

div[data-testid="stAlert"] {
    border-radius: 12px;
}

</style>
""", unsafe_allow_html=True)


# ==================================================
# 4. SESSION STATE INITIALIZATION
# ==================================================

if "colorized_result" not in st.session_state:
    st.session_state.colorized_result = None

if "sharpened_result" not in st.session_state:
    st.session_state.sharpened_result = None

if "processed_image_id" not in st.session_state:
    st.session_state.processed_image_id = None

if "comparison_slider" not in st.session_state:
    st.session_state.comparison_slider = 50


# ==================================================
# 5. LOAD TRAINED GAN GENERATOR
# ==================================================

@st.cache_resource
def load_generator():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    generator = model_module.ImprovedUNetGenerator().to(device)

    model_path = hf_hub_download(
        repo_id=REPO_ID,
        filename=MODEL_FILENAME
    )

    state_dict = torch.load(
        model_path,
        map_location=device,
        weights_only=True
    )

    model_keys = set(generator.state_dict().keys())
    checkpoint_keys = set(state_dict.keys())

    missing_keys = sorted(model_keys - checkpoint_keys)
    unexpected_keys = sorted(checkpoint_keys - model_keys)

    if missing_keys or unexpected_keys:

        raise RuntimeError(
            f"Missing keys: {missing_keys}\n"
            f"Unexpected keys: {unexpected_keys}"
        )

    generator.load_state_dict(
        state_dict,
        strict=True
    )

    generator.eval()

    return generator, device


# ==================================================
# 6. IMAGE DOWNLOAD HELPER
# ==================================================

def png_bytes(array):

    buffer = io.BytesIO()

    Image.fromarray(array).save(
        buffer,
        format="PNG"
    )

    return buffer.getvalue()


# ==================================================
# 7. IMAGE COLORIZATION FUNCTION
# ==================================================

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

    # Preserve aspect ratio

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

    # Create padded input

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

    # Predict AB channels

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

    # Restore original dimensions

    predicted_AB = cv2.resize(
        predicted_AB,
        (original_width, original_height),
        interpolation=cv2.INTER_CUBIC
    )

    # Denormalize AB channels

    predicted_AB = predicted_AB * 128.0 + 128.0

    original_AB = lab[:, :, 1:3].astype(np.float32)

    # Blend predicted and original colors

    blended_AB = (
        COLOR_STRENGTH * predicted_AB
        + (1.0 - COLOR_STRENGTH) * original_AB
    )

    blended_AB = np.clip(
        blended_AB,
        0,
        255
    )

    # Reconstruct LAB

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

    # Sharpen result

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


# ==================================================
# 8. NAVIGATION BAR
# ==================================================

nav1, nav2 = st.columns([3, 1])

with nav1:
    st.markdown("## 🎨 ColorizeAI")

with nav2:
    st.markdown("AI IMAGE RESTORATION")

st.divider()


# ==================================================
# 9. HERO SECTION
# ==================================================

with st.container(border=True):

    st.write("")

    st.markdown("✦ POWERED BY GENERATIVE AI")

    st.markdown("")

    st.markdown(
        "<h1 style='text-align:center;font-size:clamp(38px,6vw,68px);'>Bring Memories<br>Back to Life.</h1>",
        unsafe_allow_html=True
    )

    st.markdown(
        "### Restore the colors. Relive the moments."
    )

    st.write(
        "Transform black-and-white photographs into vibrant, "
        "colorful memories using deep learning and GAN technology."
    )

    st.write("")


# ==================================================
# 10. PROJECT METRICS
# ==================================================

st.write("")

m1, m2, m3 = st.columns(3)

with m1:
    with st.container(border=True):
        st.markdown("## 🧠 AI")
        st.caption("GAN Technology")

with m2:
    with st.container(border=True):
        st.markdown("## 128 × 128")
        st.caption("Model Input Resolution")

with m3:
    with st.container(border=True):
        st.markdown("## 🌈 RGB")
        st.caption("Color Output")


# ==================================================
# 11. PREMIUM IMAGE UPLOAD WORKSPACE
# ==================================================

st.write("")
st.divider()

st.markdown("## ✨ Bring Your Photograph to Life")

st.markdown(
    "Upload your black-and-white photograph and let our AI "
    "restore its colors."
)

with st.container(border=True):

    st.markdown("### 📸 Choose Your Photograph")

    st.caption(
        "Drag and drop your image below or browse your device."
    )

    uploaded_file = st.file_uploader(
        "Drop your photograph here",
        type=["jpg", "jpeg", "png", "webp"],
        help="Supported formats: JPG, JPEG, PNG and WEBP.",
        key="photo_uploader"
    )

    st.divider()

    info1, info2, info3 = st.columns(3)

    with info1:
        st.caption("🖼️ JPG / JPEG")

    with info2:
        st.caption("🌄 PNG")

    with info3:
        st.caption("✨ WEBP")

    st.caption(
        "For best results, upload a clear black-and-white photograph."
    )


# ==================================================
# 12. IMAGE PREVIEW AND PERSISTENT COLORIZATION
# ==================================================

if uploaded_file is not None:

    image_bytes = uploaded_file.getvalue()

    # Unique ID for uploaded image

    image_id = hashlib.sha256(
        image_bytes
    ).hexdigest()

    original = Image.open(
        io.BytesIO(image_bytes)
    ).convert("RGB")

    # Clear previous result only when a new image is uploaded

    if st.session_state.processed_image_id != image_id:

        st.session_state.colorized_result = None
        st.session_state.sharpened_result = None

        st.session_state.processed_image_id = None

    st.success(
        "Your photograph is ready for colorization!"
    )

    st.markdown("### Your Uploaded Photograph")

    preview_col1, preview_col2 = st.columns([2, 1])

    with preview_col1:

        st.image(
            original,
            caption="Original Photograph",
            use_container_width=True
        )

    with preview_col2:

        st.markdown("#### Image Details")

        st.write(f"Width: {original.width} px")
        st.write(f"Height: {original.height} px")
        st.write(
            f"Format: {uploaded_file.type or 'Image'}"
        )

        st.info(
            "Your image is ready for AI processing."
        )

    # Colorization button

    if st.button(
        "✨ Generate Colorized Image",
        type="primary",
        use_container_width=True,
        key="generate_button"
    ):

        try:

            with st.spinner(
                "AI is bringing your photograph to life..."
            ):

                generator, device = load_generator()

                colorized, sharpened = colorize_image(
                    original,
                    generator,
                    device
                )

                # Persist generated results

                st.session_state.colorized_result = colorized
                st.session_state.sharpened_result = sharpened
                st.session_state.processed_image_id = image_id

                # Reset slider after generating a new image

                st.session_state.comparison_slider = 50

        except Exception as error:

            st.error(
                f"Colorization failed: {error}"
            )

            st.exception(error)

    # Display results outside the button condition

    if (
        st.session_state.colorized_result is not None
        and st.session_state.processed_image_id == image_id
    ):

        colorized = st.session_state.colorized_result
        sharpened = st.session_state.sharpened_result

        st.success(
            "Your photograph has been colorized successfully!"
        )

        # ======================================
        # 13. INTERACTIVE BEFORE AND AFTER
        # ======================================

        st.write("")
        st.divider()

        st.markdown("## ✨ See the Transformation")

        st.caption(
            "Move the slider to compare your original photograph "
            "with the AI-generated colorized result."
        )

        comparison_position = st.slider(
            "Move to compare",
            min_value=0,
            max_value=100,
            value=50,
            step=1,
            key="comparison_slider"
        )

        colorized_image = Image.fromarray(
            colorized
        ).convert("RGB")

        width, height = original.size

        split_position = int(
            width * comparison_position / 100
        )

        comparison = Image.new(
            "RGB",
            (width, height)
        )

        # Original on the left

        comparison.paste(
            original.crop(
                (0, 0, split_position, height)
            ),
            (0, 0)
        )

        # Colorized on the right

        comparison.paste(
            colorized_image.crop(
                (split_position, 0, width, height)
            ),
            (split_position, 0)
        )

        st.image(
            comparison,
            use_container_width=True
        )

        label1, label2 = st.columns(2)

        with label1:
            st.caption("⚫ Original Photograph")

        with label2:
            st.caption("🌈 AI Colorized Result")

        # ======================================
        # 14. FINAL RESULTS
        # ======================================

        st.divider()

        st.markdown("## Your Final Results")

        result1, result2 = st.columns(2)

        with result1:

            st.markdown("### AI Colorized Image")

            st.image(
                colorized,
                use_container_width=True
            )

        with result2:

            st.markdown("### Sharpened Image")

            st.image(
                sharpened,
                use_container_width=True
            )

        # ======================================
        # 15. DOWNLOAD SECTION
        # ======================================

        st.divider()

        st.markdown("## Download Your Results")

        st.caption(
            "Save your restored photographs in PNG format."
        )

        download1, download2 = st.columns(2)

        with download1:

            st.download_button(
                "⬇ Download Colorized Image",
                data=png_bytes(colorized),
                file_name="colorized_image.png",
                mime="image/png",
                use_container_width=True
            )

        with download2:

            st.download_button(
                "⬇ Download Sharpened Image",
                data=png_bytes(sharpened),
                file_name="sharpened_image.png",
                mime="image/png",
                use_container_width=True
            )


# ==================================================
# 16. HOW IT WORKS
# ==================================================

st.write("")
st.divider()

st.markdown("## How ColorizeAI Works")

st.caption(
    "A deep-learning pipeline that predicts image colors."
)

f1, f2, f3 = st.columns(3)

with f1:

    with st.container(border=True):

        st.markdown("## 📸")
        st.markdown("### 01. Upload")

        st.write(
            "Upload a black-and-white photograph. "
            "The image is converted into LAB color space for processing."
        )

with f2:

    with st.container(border=True):

        st.markdown("## 🧠")
        st.markdown("### 02. AI Processing")

        st.write(
            "An Improved U-Net Generator predicts the missing "
            "color information using trained neural network weights."
        )

with f3:

    with st.container(border=True):

        st.markdown("## 🎨")
        st.markdown("### 03. Colorize")

        st.write(
            "Predicted color channels are combined with image "
            "brightness to reconstruct the final RGB photograph."
        )


# ==================================================
# 17. TECHNOLOGY SECTION
# ==================================================

st.write("")
st.divider()

st.markdown("## Built With AI Technology")

st.caption(
    "The technologies behind this image colorization project."
)

t1, t2, t3, t4 = st.columns(4)

with t1:
    with st.container(border=True):
        st.markdown("### PyTorch")
        st.caption("Deep Learning")

with t2:
    with st.container(border=True):
        st.markdown("### OpenCV")
        st.caption("Image Processing")

with t3:
    with st.container(border=True):
        st.markdown("### U-Net GAN")
        st.caption("Neural Network")

with t4:
    with st.container(border=True):
        st.markdown("### Streamlit")
        st.caption("Web Application")


# ==================================================
# 18. FOOTER
# ==================================================

st.write("")
st.divider()

with st.container(border=True):

    st.markdown(
        "<h2 style='text-align:center;color:#c4b5fd;'>🎨 ColorizeAI</h2>",
        unsafe_allow_html=True
    )

    st.caption(
        "Bringing memories back to life with Artificial Intelligence."
    )

    st.caption(
        "AI Image Colorization Using Generative Adversarial Networks"
    )

    st.caption(
        "Built with Python · PyTorch · OpenCV · Streamlit"
    )
