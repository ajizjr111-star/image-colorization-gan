import streamlit as st
import streamlit.components.v1 as components
import torch
import cv2
import numpy as np
import io
import base64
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

REPO_ID = "theajiz/image-colorization-gan"
MODEL_FILENAME = "colorization_generator.pth"

IMAGE_SIZE = 128
COLOR_STRENGTH = 0.80


# ==================================================
# 2. CUSTOM CSS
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

.gallery-card {
    background: linear-gradient(145deg, #1c1934, #111426);
    border: 1px solid #7544c766;
    border-radius: 18px;
    padding: 22px;
    min-height: 170px;
    transition: 0.25s ease;
}

.gallery-card:hover {
    border-color: #a855f7;
    box-shadow: 0 8px 25px #7c3aed22;
    transform: translateY(-3px);
}

.gallery-icon {
    font-size: 36px;
    margin-bottom: 12px;
}

.gallery-title {
    color: #ffffff;
    font-family: 'Outfit', sans-serif;
    font-size: 21px;
    font-weight: 700;
}

.gallery-description {
    color: #aaa4c0;
    font-size: 14px;
    line-height: 1.6;
}

.top-nav {
    display: flex;
    flex-wrap: wrap;
    justify-content: center;
    gap: 10px;
    margin: 10px 0 24px 0;
    padding: 12px;
    background: rgba(21, 21, 42, 0.82);
    border: 1px solid #7544c766;
    border-radius: 14px;
}

.top-nav a {
    color: #e9ddff !important;
    text-decoration: none !important;
    padding: 8px 13px;
    border-radius: 9px;
    font-size: 13px;
    font-weight: 700;
}

.top-nav a:hover {
    background: #38215e;
    color: #ffffff !important;
}

</style>
""", unsafe_allow_html=True)


# ==================================================
# 3. SESSION STATE
# ==================================================

if "colorized_result" not in st.session_state:
    st.session_state.colorized_result = None

if "sharpened_result" not in st.session_state:
    st.session_state.sharpened_result = None

if "processed_image_id" not in st.session_state:
    st.session_state.processed_image_id = None


# ==================================================
# 4. LOAD TRAINED GAN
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

    generator.load_state_dict(state_dict, strict=True)
    generator.eval()

    return generator, device


# ==================================================
# 5. DOWNLOAD HELPER
# ==================================================

def png_bytes(array):

    buffer = io.BytesIO()

    Image.fromarray(array).save(
        buffer,
        format="PNG"
    )

    return buffer.getvalue()


# ==================================================
# 6. IMAGE COLORIZATION
# ==================================================

def colorize_image(image, generator, device):

    rgb = np.array(image.convert("RGB"))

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

    new_width = max(1, round(original_width * scale))
    new_height = max(1, round(original_height * scale))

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

    with torch.no_grad():
        predicted_AB = generator(input_tensor)

    predicted_AB = (
        predicted_AB.squeeze(0)
        .cpu()
        .numpy()
    )

    predicted_AB = predicted_AB[
        :,
        top:top + new_height,
        left:left + new_width
    ]

    predicted_AB = np.transpose(
        predicted_AB,
        (1, 2, 0)
    )

    predicted_AB = cv2.resize(
        predicted_AB,
        (original_width, original_height),
        interpolation=cv2.INTER_CUBIC
    )

    predicted_AB = predicted_AB * 128.0 + 128.0

    original_AB = lab[:, :, 1:3].astype(np.float32)

    blended_AB = (
        COLOR_STRENGTH * predicted_AB
        + (1.0 - COLOR_STRENGTH) * original_AB
    )

    blended_AB = np.clip(blended_AB, 0, 255)

    output_LAB = np.zeros_like(lab)

    output_LAB[:, :, 0] = L
    output_LAB[:, :, 1:3] = blended_AB.astype(np.uint8)

    colorized = cv2.cvtColor(
        output_LAB,
        cv2.COLOR_LAB2RGB
    )

    sharpened = Image.fromarray(
        colorized
    ).filter(
        ImageFilter.UnsharpMask(
            radius=1.5,
            percent=150,
            threshold=3
        )
    )

    return colorized, np.array(sharpened)


# ==================================================
# 7. BEFORE AND AFTER COMPARISON VIEWER
# ==================================================

def create_comparison_viewer(original, colorized):

    original_buffer = io.BytesIO()
    original.save(original_buffer, format="PNG")

    original_base64 = base64.b64encode(
        original_buffer.getvalue()
    ).decode("utf-8")

    colorized_buffer = io.BytesIO()

    Image.fromarray(colorized).save(
        colorized_buffer,
        format="PNG"
    )

    colorized_base64 = base64.b64encode(
        colorized_buffer.getvalue()
    ).decode("utf-8")

    width, height = original.size

    return f"""
    <!DOCTYPE html>
    <html>
    <head>
    <meta name="viewport" content="width=device-width, initial-scale=1">

    <style>

    * {{ box-sizing: border-box; }}

    body {{
        margin: 0;
        padding: 0;
        background: transparent;
        font-family: Arial, sans-serif;
    }}

    .comparison-container {{
        position: relative;
        width: 100%;
        overflow: hidden;
        border-radius: 18px;
        aspect-ratio: {width} / {height};
        background: #151329;
        box-shadow: 0 10px 35px rgba(124, 58, 237, 0.18);
        user-select: none;
    }}

    .comparison-container img {{
        position: absolute;
        inset: 0;
        width: 100%;
        height: 100%;
        object-fit: fill;
        display: block;
        pointer-events: none;
    }}

    .after-image {{
        clip-path: inset(0 50% 0 0);
    }}

    .comparison-line {{
        position: absolute;
        top: 0;
        bottom: 0;
        left: 50%;
        width: 3px;
        background: white;
        transform: translateX(-50%);
        z-index: 5;
        pointer-events: none;
    }}

    .comparison-handle {{
        position: absolute;
        top: 50%;
        left: 50%;
        width: 54px;
        height: 54px;
        border-radius: 50%;
        background: linear-gradient(135deg, #9333ea, #c084fc);
        border: 3px solid white;
        transform: translate(-50%, -50%);
        display: flex;
        align-items: center;
        justify-content: center;
        color: white;
        font-size: 21px;
        box-shadow: 0 0 22px rgba(168, 85, 247, 0.6);
    }}

    .image-label {{
        position: absolute;
        top: 18px;
        z-index: 6;
        padding: 9px 15px;
        border-radius: 9px;
        font-size: 12px;
        font-weight: 800;
        letter-spacing: 1px;
        color: white;
        pointer-events: none;
    }}

    .before-label {{
        left: 18px;
        background: rgba(15, 15, 25, 0.75);
    }}

    .after-label {{
        right: 18px;
        background: rgba(124, 58, 237, 0.85);
    }}

    .comparison-input {{
        position: absolute;
        inset: 0;
        width: 100%;
        height: 100%;
        opacity: 0;
        cursor: ew-resize;
        z-index: 10;
        margin: 0;
    }}

    </style>
    </head>

    <body>

    <div class="comparison-container">

        <img src="data:image/png;base64,{original_base64}"
             alt="Original photograph">

        <img class="after-image" id="afterImage"
             src="data:image/png;base64,{colorized_base64}"
             alt="Colorized photograph">

        <div class="image-label before-label">BEFORE</div>
        <div class="image-label after-label">AFTER ✨</div>

        <div class="comparison-line" id="divider">
            <div class="comparison-handle">↔</div>
        </div>

        <input class="comparison-input"
               id="slider"
               type="range"
               min="0"
               max="100"
               value="50"
               aria-label="Compare photographs">

    </div>

    <script>

    const slider = document.getElementById("slider");
    const afterImage = document.getElementById("afterImage");
    const divider = document.getElementById("divider");

    function updateComparison() {{

        const value = slider.value;

        afterImage.style.clipPath =
            `inset(0 ${{100 - value}}% 0 0)`;

        divider.style.left = value + "%";

    }}

    slider.addEventListener("input", updateComparison);
    updateComparison();

    </script>

    </body>
    </html>
    """


# ==================================================
# 8. NAVIGATION
# ==================================================

nav1, nav2 = st.columns([3, 1])

with nav1:
    st.markdown("## 🎨 ColorizeAI")

with nav2:
    st.markdown("AI IMAGE RESTORATION")

st.divider()

# In-page navigation
st.markdown("""
<div class="top-nav">
    <a href="#about-the-project">About</a>
    <a href="#explore-ai-colorization">Explore</a>
    <a href="#bring-your-photograph-to-life">Colorize</a>
    <a href="#how-colorizeai-works">How It Works</a>
    <a href="#built-with-ai-technology">Technology</a>
    <a href="#model-evaluation">Evaluation</a>
</div>
""", unsafe_allow_html=True)


# ==================================================
# 9. HERO
# ==================================================

with st.container(border=True):

    st.markdown("✦ POWERED BY GENERATIVE AI")

    st.markdown(
        "<h1 style='text-align:center;font-size:clamp(38px,6vw,68px);'>"
        "Bring Memories<br>Back to Life.</h1>",
        unsafe_allow_html=True
    )

    st.markdown(
        "<p style='text-align:center;color:#c4b5fd;font-size:20px;'>"
        "Restore the colors. Relive the moments.</p>",
        unsafe_allow_html=True
    )

    st.markdown(
        "<p style='text-align:center;'>"
        "Transform black-and-white photographs into vibrant, "
        "colorful memories using deep learning and GAN technology."
        "</p>",
        unsafe_allow_html=True
    )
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
# 11. ABOUT THE PROJECT
# ==================================================

st.write("")
st.divider()

st.markdown('<div id="about-the-project"></div>', unsafe_allow_html=True)
st.markdown("## About the Project")

st.write(
    "ColorizeAI is a deep-learning application that converts "
    "black-and-white photographs into color images. It uses a "
    "Generative Adversarial Network (GAN) with an Improved U-Net "
    "Generator to predict the missing color information."
)

about1, about2 = st.columns([1.15, 1])

with about1:
    with st.container(border=True):
        st.markdown("### 🎯 Project Objective")
        st.write(
            "The objective is to explore automatic image colorization "
            "using deep learning. The model receives image brightness "
            "information and predicts the corresponding color channels "
            "to reconstruct a color photograph."
        )

        st.markdown("### 🧠 Proposed Approach")
        st.write(
            "The application converts an RGB image into LAB color space, "
            "uses the L channel as input to the trained generator, and "
            "combines the predicted AB channels with the brightness "
            "channel to produce the final RGB image."
        )

with about2:
    with st.container(border=True):
        st.markdown("### 📚 Dataset")
        st.write("Oxford-IIIT Pet dataset")
        st.markdown("### 🏗️ Model Architecture")
        st.write("Improved U-Net Generator with PatchGAN training")
        st.markdown("### 🖼️ Input Resolution")
        st.write("128 × 128 pixels")
        st.markdown("### 🎨 Output")
        st.write("RGB color image")

st.info(
    "The model was trained using pet images. Results on portraits, "
    "landscapes and other image categories are generalization tests; "
    "their color predictions are not guaranteed to match the original scene."
)


# ==================================================
# 12. SAMPLE TRANSFORMATION GALLERY
# ==================================================

st.write("")
st.divider()

st.markdown('<div id="explore-ai-colorization"></div>', unsafe_allow_html=True)
st.markdown("## 🖼️ Explore AI Colorization")

st.caption(
    "Discover the types of photographs our colorization model "
    "is designed to transform."
)

gallery_items = [
    (
        "👤",
        "Portraits",
        "Restore natural-looking skin tones and bring old "
        "portrait photographs back to life."
    ),
    (
        "🐈",
        "Pets & Animals",
        "Add predicted colors to animal photographs while "
        "preserving important image details."
    ),
    (
        "🌄",
        "Nature & Landscapes",
        "Explore AI-generated colors for scenery, outdoor "
        "photographs and natural environments."
    )
]

g1, g2, g3 = st.columns(3)

for column, item in zip([g1, g2, g3], gallery_items):

    icon, title, description = item

    with column:

        st.markdown(
            f"""
            <div class="gallery-card">
                <div class="gallery-icon">{icon}</div>
                <div class="gallery-title">{title}</div>
                <div class="gallery-description">
                    {description}
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

st.caption(
    "These are illustrative categories, not pre-generated "
    "before-and-after model outputs."
)
# ==================================================
# 13. IMAGE UPLOAD
# ==================================================

st.write("")
st.divider()

st.markdown('<div id="bring-your-photograph-to-life"></div>', unsafe_allow_html=True)
st.markdown("## ✨ Bring Your Photograph to Life")

st.write(
    "Upload your black-and-white photograph and let our AI "
    "restore its colors."
)

with st.container(border=True):

    st.markdown("### 📸 Choose Your Photograph")

    uploaded_file = st.file_uploader(
        "Drop your photograph here",
        type=["jpg", "jpeg", "png", "webp"],
        help="Supported formats: JPG, JPEG, PNG and WEBP.",
        key="photo_uploader"
    )

    st.caption(
        "For best results, upload a clear photograph."
    )


# ==================================================
# 14. PROCESS UPLOADED IMAGE
# ==================================================

if uploaded_file is not None:

    image_bytes = uploaded_file.getvalue()

    image_id = hashlib.sha256(
        image_bytes
    ).hexdigest()

    original = Image.open(
        io.BytesIO(image_bytes)
    ).convert("RGB")

    if st.session_state.processed_image_id != image_id:

        st.session_state.colorized_result = None
        st.session_state.sharpened_result = None
        st.session_state.processed_image_id = None

    st.success("Your photograph is ready for colorization!")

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
        st.write(f"Format: {uploaded_file.type or 'Image'}")

        st.info("Your image is ready for AI processing.")


    # ==================================================
    # 15. GENERATE COLORIZED IMAGE
    # ==================================================

    if st.button(
        "✨ Generate Colorized Image",
        type="primary",
        use_container_width=True,
        key="generate_button"
    ):

        status = st.status(
            "Initializing ColorizeAI...",
            expanded=True
        )

        try:

            status.write("🔄 Loading the trained GAN model...")

            generator, device = load_generator()

            status.update(
                label="AI model loaded successfully!",
                state="running"
            )

            status.write("🔍 Analyzing your photograph...")

            status.write("🎨 Generating predicted color channels...")

            colorized, sharpened = colorize_image(
                original,
                generator,
                device
            )

            status.write("✨ Completing image restoration...")

            st.session_state.colorized_result = colorized
            st.session_state.sharpened_result = sharpened
            st.session_state.processed_image_id = image_id

            status.update(
                label="Your photograph has been restored!",
                state="complete",
                expanded=False
            )

        except Exception as error:

            status.update(
                label="Colorization failed",
                state="error"
            )

            st.error(f"Colorization failed: {error}")
            st.exception(error)


    # ==================================================
    # 16. DISPLAY RESULTS
    # ==================================================

    if (
        st.session_state.colorized_result is not None
        and st.session_state.processed_image_id == image_id
    ):

        colorized = st.session_state.colorized_result
        sharpened = st.session_state.sharpened_result

        st.success(
            "Your photograph has been colorized successfully!"
        )


        # ==============================================
        # 17. COMPARISON SLIDER
        # ==============================================

        st.write("")
        st.divider()

        st.markdown("## ✨ Experience the Transformation")

        st.caption(
            "Drag the slider across the photograph to reveal "
            "the AI-powered color restoration."
        )

        comparison_html = create_comparison_viewer(
            original,
            colorized
        )

        comparison_height = min(
            750,
            max(300, int(700 * original.height / original.width))
        )

        components.html(
            comparison_html,
            height=comparison_height,
            scrolling=False
        )


        # ==============================================
        # 18. FINAL RESULTS
        # ==============================================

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


        # ==============================================
        # 19. DOWNLOADS
        # ==============================================

        st.divider()

        st.markdown("## Download Your Results")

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
# 20. HOW IT WORKS
# ==================================================

st.write("")
st.divider()

st.markdown('<div id="how-colorizeai-works"></div>', unsafe_allow_html=True)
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
            "The image is converted into LAB color space."
        )

with f2:

    with st.container(border=True):

        st.markdown("## 🧠")
        st.markdown("### 02. AI Processing")

        st.write(
            "The Improved U-Net Generator predicts missing "
            "color information using trained neural network weights."
        )

with f3:

    with st.container(border=True):

        st.markdown("## 🎨")
        st.markdown("### 03. Colorize")

        st.write(
            "Predicted color channels are combined with "
            "brightness information to reconstruct an RGB image."
        )


# ==================================================
# 21. TECHNOLOGY
# ==================================================

st.write("")
st.divider()

st.markdown('<div id="built-with-ai-technology"></div>', unsafe_allow_html=True)
st.markdown("## Built With AI Technology")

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
# 22. MODEL EVALUATION
# ==================================================

st.write("")
st.divider()

st.markdown('<div id="model-evaluation"></div>', unsafe_allow_html=True)
st.markdown("## 📊 Model Evaluation")

st.caption(
    "An overview of the training results and visual testing "
    "performed using ColorizeAI."
)


# TRAINING PERFORMANCE

with st.container(border=True):

    st.markdown("### Training Performance")

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        st.metric("Original GAN", "10 epochs")

    with c2:
        st.metric("Improved GAN", "10 epochs")

    with c3:
        st.metric("Input resolution", "128 × 128")

    with c4:
        st.metric("Dataset", "3,680 images")

    st.markdown("#### Improved GAN — Epoch 10")

    loss1, loss2, loss3, loss4 = st.columns(4)

    with loss1:
        st.metric("Generator loss", "9.6097")

    with loss2:
        st.metric("Discriminator loss", "0.5354")

    with loss3:
        st.metric("Adversarial loss", "1.2514")

    with loss4:
        st.metric("L1 loss", "0.0836")

    st.caption(
        "These are recorded training losses, not accuracy "
        "or independently measured image-quality scores."
    )


# VISUAL TESTING

with st.container(border=True):

    st.markdown("### Visual Testing Results")

    st.write(
        "The deployed application was tested using three "
        "different image categories."
    )

    st.markdown("#### 1. Pet photographs")

    st.write(
        "The rabbit photograph was successfully processed. "
        "The output displayed predicted colors while preserving "
        "the main subject and its structure."
    )

    st.markdown("#### 2. Human portraits")

    st.write(
        "A human portrait was successfully processed. The output "
        "showed predicted warm tones and preserved facial structure. "
        "This is an out-of-dataset generalization test."
    )

    st.markdown("#### 3. Nature and landscapes")

    st.write(
        "A mountain and lake landscape was successfully processed. "
        "The output retained major structures such as mountains, "
        "trees, sky and water reflections. This is also an "
        "out-of-dataset test."
    )


# KEY OBSERVATIONS

with st.container(border=True):

    st.markdown("### Key Observations")

    st.markdown("""
    - The deployed generator successfully processed all three
      uploaded test photographs.
    - The application preserved the original image dimensions.
    - LAB color-space processing was used for color reconstruction.
    - The sharpening stage improved the perceived definition
      of some image edges.
    - Color predictions varied according to the image content.
    """)


# LIMITATIONS

with st.container(border=True):

    st.markdown("### Limitations")

    st.markdown("""
    - The training dataset consisted of Oxford-IIIT Pet images.
    - Human portraits and landscapes were not part of the
      stated training dataset.
    - Successful processing does not establish color accuracy.
    - The 128 × 128 model input limits fine-detail recovery.
    - Predicted colors may differ from the original real-world colors.
    """)


# FUTURE SCOPE

with st.container(border=True):

    st.markdown("### Future Scope")

    st.markdown("""
    1. Train using a larger and more diverse image dataset.
    2. Evaluate using quantitative image-quality metrics.
    3. Experiment with higher-resolution model inputs.
    4. Improve fine-detail preservation.
    5. Explore better generalization across image categories.
    """)


# ==================================================
# 23. FOOTER
# ==================================================

st.write("")
st.divider()

with st.container(border=True):

    st.markdown(
        "<h2 style='text-align:center;color:#c4b5fd;'>"
        "🎨 ColorizeAI</h2>",
        unsafe_allow_html=True
    )

    st.markdown(
        "<p style='text-align:center;'>"
        "Bringing memories back to life with Artificial Intelligence."
        "</p>",
        unsafe_allow_html=True
    )

    st.caption(
        "AI Image Colorization Using Generative Adversarial Networks"
    )

    st.caption(
        "Built with Python · PyTorch · OpenCV · Streamlit"
    )
