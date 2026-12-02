
import streamlit as st
import torch
import cv2
import numpy as np
import io

import model as model_module

from PIL import Image, ImageFilter
from huggingface_hub import hf_hub_download


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="ColorizeAI | AI Image Colorization",
    page_icon="🎨",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# ==========================================
# 2. CONFIGURATION
# ==========================================

REPO_ID = "theajiz/image-colorization-gan"
MODEL_FILENAME = "colorization_generator.pth"

IMAGE_SIZE = 128
COLOR_STRENGTH = 0.70


# ==========================================
# 3. CUSTOM CSS
# ==========================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Outfit:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background:
        radial-gradient(ellipse at 15% 5%, #25134b 0%, transparent 38%),
        radial-gradient(ellipse at 90% 35%, #171b46 0%, transparent 35%),
        #090a16;
    color: #f5f3ff;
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

.hero-box {
    background: linear-gradient(135deg, #1b1238, #171a39);
    border: 1px solid #8b5cf644;
    border-radius: 26px;
    padding: 55px 25px;
    text-align: center;
    margin: 25px 0 35px;
}

.hero-tag {
    color: #c4b5fd;
    background: #7c3aed25;
    border: 1px solid #a78bfa66;
    border-radius: 30px;
    padding: 9px 18px;
    font-size: 13px;
    font-weight: 700;
}

.metric-box {
    background: #19172d;
    border: 1px solid #a78bfa33;
    border-radius: 16px;
    padding: 20px 10px;
    text-align: center;
}

.metric-value {
    color: #c4b5fd;
    font-size: 25px;
    font-weight: 800;
}

.metric-label {
    color: #aaa4c1;
    font-size: 13px;
}

.feature-box {
    background: linear-gradient(145deg, #1c1835, #111426);
    border: 1px solid #a78bfa33;
    border-radius: 18px;
    padding: 22px;
    min-height: 185px;
}

.feature-box p {
    color: #aaa4c1;
    font-size: 14px;
    line-height: 1.7;
}

.footer-box {
    border-top: 1px solid #ffffff22;
    margin-top: 55px;
    padding: 30px 10px;
    text-align: center;
    color: #aaa4c1;
}

.section-subtitle {
    color: #aaa4c1;
    line-height: 1.7;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# 4. LOAD TRAINED GENERATOR
# ==========================================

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


# ==========================================
# 5. IMAGE DOWNLOAD HELPER
# ==========================================

def png_bytes(array):

    buffer = io.BytesIO()

    Image.fromarray(array).save(
        buffer,
        format="PNG"
    )

    return buffer.getvalue()


# ==========================================
# 6. IMAGE COLORIZATION
# ==========================================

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


# ==========================================
# 7. NAVIGATION BAR
# ==========================================

nav1, nav2 = st.columns([3, 1])

with nav1:

    st.markdown(
        "## 🎨 ColorizeAI"
    )

with nav2:

    st.markdown(
        "<p style='text-align:right;color:#c4b5fd;'>AI IMAGE RESTORATION</p>",
        unsafe_allow_html=True
    )

st.divider()


# ==========================================
# 8. HERO SECTION
# ==========================================

st.markdown(
    """
    <div class="hero-box">
        <span class="hero-tag">
            ✦ POWERED BY GENERATIVE AI
        </span>
    </div>
    """,
    unsafe_allow_html=True
)

st.markdown(
    "<h1 style='text-align:center;font-size:clamp(36px,6vw,62px);'>Bring Memories Back to Life.</h1>",
    unsafe_allow_html=True
)

st.markdown(
    """
    <p style='text-align:center;color:#c4b5fd;font-size:17px;line-height:1.8;'>
        Transform black-and-white photographs into vibrant,
        colorful memories using deep learning and Generative
        Adversarial Networks.
    </p>
    """,
    unsafe_allow_html=True
)


# ==========================================
# 9. PROJECT METRICS
# ==========================================

st.write("")

m1, m2, m3 = st.columns(3)

with m1:
    st.markdown(
        """
        <div class="metric-box">
            <div class="metric-value">AI</div>
            <div class="metric-label">GAN Technology</div>
        </div>
        """,
        unsafe_allow_html=True
    )

with m2:
    st.markdown(
        """
        <div class="metric-box">
            <div class="metric-value">128 × 128</div>
            <div class="metric-label">Model Input Resolution</div>
        </div>
        """,
        unsafe_allow_html=True
    )

with m3:
    st.markdown(
        """
        <div class="metric-box">
            <div class="metric-value">RGB</div>
            <div class="metric-label">Color Output</div>
        </div>
        """,
        unsafe_allow_html=True
    )


# ==========================================
# 10. IMAGE UPLOAD
# ==========================================

st.markdown("## Start Colorizing")

st.markdown(
    "<p class='section-subtitle'>Upload a black-and-white photograph and let AI bring it to life.</p>",
    unsafe_allow_html=True
)

uploaded_file = st.file_uploader(
    "Choose your photograph",
    type=["jpg", "jpeg", "png", "webp"],
    help="Upload a black-and-white photograph."
)


# ==========================================
# 11. IMAGE PREVIEW AND PROCESSING
# ==========================================

if uploaded_file is not None:

    original = Image.open(
        uploaded_file
    ).convert("RGB")

    st.markdown("### 📷 Your Uploaded Photograph")

    st.image(
        original,
        caption="Original Photograph",
        use_container_width=True
    )

    if st.button(
        "✨ Generate Colorized Image",
        type="primary",
        use_container_width=True
    ):

        try:

            with st.spinner(
                "Initializing GAN and generating colors..."
            ):

                generator, device = load_generator()

                colorized, sharpened = colorize_image(
                    original,
                    generator,
                    device
                )

            st.success(
                "Your photograph has been colorized successfully!"
            )

            # ==================================
            # BEFORE AND AFTER
            # ==================================

            st.markdown("## Your Transformation")

            st.markdown(
                "<p class='section-subtitle'>Compare your original photograph with the AI-generated result.</p>",
                unsafe_allow_html=True
            )

            col1, col2 = st.columns(2)

            with col1:

                st.markdown("### Original Photograph")

                st.image(
                    original,
                    use_container_width=True
                )

            with col2:

                st.markdown("### ✨ AI Colorized Result")

                st.image(
                    colorized,
                    use_container_width=True
                )

            # ==================================
            # DOWNLOAD RESULTS
            # ==================================

            st.divider()

            st.markdown("## Download Your Results")

            st.markdown(
                "<p class='section-subtitle'>Save your restored photograph in PNG format.</p>",
                unsafe_allow_html=True
            )

            d1, d2 = st.columns(2)

            with d1:

                st.download_button(
                    "⬇ Download Colorized Image",
                    data=png_bytes(colorized),
                    file_name="colorized_image.png",
                    mime="image/png",
                    use_container_width=True
                )

            with d2:

                st.download_button(
                    "⬇ Download Sharpened Image",
                    data=png_bytes(sharpened),
                    file_name="sharpened_image.png",
                    mime="image/png",
                    use_container_width=True
                )

            with st.expander("View Sharpened Result"):

                st.image(
                    sharpened,
                    use_container_width=True
                )

        except Exception as error:

            st.error(
                f"Colorization failed: {error}"
            )

            st.exception(error)


# ==========================================
# 12. HOW IT WORKS
# ==========================================

st.markdown("## How ColorizeAI Works")

st.markdown(
    "<p class='section-subtitle'>A deep-learning pipeline that predicts image colors.</p>",
    unsafe_allow_html=True
)

f1, f2, f3 = st.columns(3)

with f1:

    st.markdown(
        """
        <div class="feature-box">
            <h2>📸</h2>
            <h3>01. Upload</h3>
            <p>
                Upload a black-and-white photograph.
                The image is converted into LAB color space
                for processing.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

with f2:

    st.markdown(
        """
        <div class="feature-box">
            <h2>🧠</h2>
            <h3>02. AI Processing</h3>
            <p>
                An Improved U-Net Generator predicts the
                missing color information using trained
                neural network weights.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

with f3:

    st.markdown(
        """
        <div class="feature-box">
            <h2>🎨</h2>
            <h3>03. Colorize</h3>
            <p>
                Predicted color channels are combined
                with image brightness to reconstruct
                the final RGB photograph.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )


# ==========================================
# 13. TECHNOLOGIES
# ==========================================

st.markdown("## Built With AI Technology")

st.markdown(
    "<p class='section-subtitle'>The technologies behind this image colorization project.</p>",
    unsafe_allow_html=True
)

t1, t2, t3, t4 = st.columns(4)

technology_list = [
    ("PyTorch", "Deep Learning"),
    ("OpenCV", "Image Processing"),
    ("U-Net GAN", "Neural Network"),
    ("Streamlit", "Web Application")
]

for col, (name, description) in zip(
    [t1, t2, t3, t4],
    technology_list
):

    with col:

        st.markdown(
            f"""
            <div class="metric-box">
                <div class="metric-value" style="font-size:19px;">
                    {name}
                </div>
                <div class="metric-label">
                    {description}
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )


# ==========================================
# 14. FOOTER
# ==========================================

st.markdown(
    """
    <div class="footer-box">
        <h2 style="color:#c4b5fd;">🎨 ColorizeAI</h2>
        <p>
            Bringing memories back to life with Artificial Intelligence.
        </p>
        <p>
            AI Image Colorization Using Generative Adversarial Networks
        </p>
        <p>
            Built with Python · PyTorch · OpenCV · Streamlit
        </p>
    </div>
    """,
    unsafe_allow_html=True
)
