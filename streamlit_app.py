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

hr {
    margin-top: 12px !important;
    margin-bottom: 24px !important;
    border-color: rgba(167,139,250,.22) !important;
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

/* Navigation */

a[href="#home"],
a[href="#colorize"],
a[href="#how-it-works"],
a[href="#project-information"] {
    display: inline-block;
    text-decoration: none !important;
    color: #e9ddff !important;
    background: rgba(124,58,237,.13);
    border: 1px solid rgba(167,139,250,.25);
    padding: 9px 18px;
    border-radius: 12px;
    font-weight: 600;
    transition: all .25s ease;
}

a[href="#home"]:hover,
a[href="#colorize"]:hover,
a[href="#how-it-works"]:hover,
a[href="#project-information"]:hover {
    background: linear-gradient(100deg,#7c3aed,#a855f7);
    color: white !important;
    border-color: #c084fc;
    box-shadow: 0 5px 20px rgba(168,85,247,.3);
    transform: translateY(-2px);
}

/* Hero heading */

.hero-heading {
    font-family: 'Outfit', sans-serif;
    font-size: clamp(38px, 5vw, 60px);
    font-weight: 800;
    line-height: 1.08;
    letter-spacing: -1.5px;
    background: linear-gradient(100deg,#ffffff,#d8b4fe,#a78bfa);
    -webkit-background-clip: text;
    background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 18px;
}

.hero-description {
    color: #c4b5fd;
    font-size: 17px;
    line-height: 1.8;
}

/* Gallery */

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

if "go_to_upload" not in st.session_state:
    st.session_state.go_to_upload = False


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

    # Updated sharpening settings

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
        box-shadow: 0 10px 35px rgba(124,58,237,.18);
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
        background: linear-gradient(135deg,#9333ea,#c084fc);
        border: 3px solid white;
        transform: translate(-50%,-50%);
        display: flex;
        align-items: center;
        justify-content: center;
        color: white;
        font-size: 21px;
        box-shadow: 0 0 22px rgba(168,85,247,.6);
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
        background: rgba(15,15,25,.75);
    }}

    .after-label {{
        right: 18px;
        background: rgba(124,58,237,.85);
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

st.markdown(
    '<div id="home"></div>',
    unsafe_allow_html=True
)

nav1, nav2 = st.columns([3, 1])

with nav1:
    st.markdown(
        "<div style='font-family:Outfit,sans-serif;"
        "font-size:30px;font-weight:800;color:#c4b5fd;"
        "padding:4px 0;'>🎨 ColorizeAI</div>",
        unsafe_allow_html=True
    )

with nav2:
    st.markdown(
        "<div style='text-align:right;color:#aaa4c0;"
        "font-size:13px;padding-top:12px;'>"
        "AI IMAGE RESTORATION</div>",
        unsafe_allow_html=True
    )

link1, link2, link3, link4 = st.columns(4)

with link1:
    st.markdown("[⌂ Home](#home)")

with link2:
    st.markdown("[✨ Colorize](#colorize)")

with link3:
    st.markdown("[⚙ How It Works](#how-it-works)")

with link4:
    st.markdown("[ⓘ About](#project-information)")

st.divider()


# ==================================================
# 9. PREMIUM HERO SECTION
# ==================================================

hero_left, hero_right = st.columns(
    [1.1, 1],
    gap="large"
)

with hero_left:

    st.write("")
    st.write("")

    st.markdown(
        "<span style='background:#39215e;color:#d8b4fe;"
        "padding:8px 14px;border-radius:30px;font-size:12px;"
        "font-weight:700;letter-spacing:1px;'>"
        "✦ POWERED BY GENERATIVE AI</span>",
        unsafe_allow_html=True
    )

    st.write("")

    st.markdown(
        "<div class='hero-heading'>"
        "Bring Memories<br>Back to Life."
        "</div>",
        unsafe_allow_html=True
    )

    st.markdown(
        "<div class='hero-description'>"
        "Restore the colors. Relive the moments.<br>"
        "Transform black-and-white photographs into "
        "vibrant memories using deep learning and GAN technology."
        "</div>",
        unsafe_allow_html=True
    )

    st.write("")

    if st.button(
        "✨ Start Colorizing",
        type="primary",
        use_container_width=True
    ):
        st.session_state.go_to_upload = True

    st.caption(
        "AI-powered image colorization · Improved U-Net GAN"
    )


# ==================================================
# 10. ANIMATED HERO VISUAL
# ==================================================

with hero_right:

    hero_visual_html = """
    <!DOCTYPE html>
    <html>
    <head>

    <meta name="viewport" content="width=device-width, initial-scale=1">

    <style>

    * {
        box-sizing: border-box;
    }

    body {
        margin: 0;
        padding: 8px;
        background: transparent;
        font-family: Arial, sans-serif;
    }

    .hero-card {
        padding: 24px;
        min-height: 390px;
        border-radius: 24px;
        border: 1px solid rgba(167,139,250,.4);

        background:
            radial-gradient(
                circle at 75% 20%,
                #55308c 0%,
                transparent 42%
            ),
            linear-gradient(145deg,#21183e,#111426);

        color: white;

        animation: cardGlow 4s ease-in-out infinite alternate;
    }

    @keyframes cardGlow {
        from {
            box-shadow: 0 15px 35px rgba(124,58,237,.15);
        }

        to {
            box-shadow: 0 15px 50px rgba(168,85,247,.38);
        }
    }

    .visual-title {
        color: #e9ddff;
        font-size: 14px;
        font-weight: 700;
        letter-spacing: 1px;
        margin-bottom: 22px;
    }

    .landscape {
        display: flex;
        height: 230px;
        width: 100%;
        overflow: hidden;
        border-radius: 16px;
        border: 1px solid rgba(255,255,255,.2);
    }

    .half {
        position: relative;
        width: 50%;
        overflow: hidden;
    }

    .before {
        background: linear-gradient(
            180deg,
            #999999 0%,
            #666666 60%,
            #414141 100%
        );
    }

    .after {
        background: linear-gradient(
            180deg,
            #7653a9 0%,
            #e3a1ae 55%,
            #42766a 100%
        );
    }

    .sun {
        position: absolute;
        width: 52px;
        height: 52px;
        border-radius: 50%;
        top: 28px;
        left: 50%;
        transform: translateX(-50%);
        background: #eeeeee;
    }

    .after .sun {
        background: #ffe0a0;
        box-shadow: 0 0 30px #ffe0a088;
    }

    .mountain {
        position: absolute;
        bottom: 0;
        left: -25px;
        width: 0;
        height: 0;
        border-left: 115px solid transparent;
        border-right: 115px solid transparent;
        border-bottom: 145px solid #555555;
    }

    .before .mountain {
        border-bottom-color: #555555;
    }

    .after .mountain {
        border-bottom-color: #315b70;
    }

    .mountain.second {
        left: 45px;
        border-left-width: 90px;
        border-right-width: 90px;
        border-bottom-width: 105px;
    }

    .before .mountain.second {
        border-bottom-color: #777777;
    }

    .after .mountain.second {
        border-bottom-color: #416f62;
    }

    .divider {
        position: relative;
        width: 3px;
        background: white;
        box-shadow: 0 0 12px white;
        z-index: 2;
        overflow: hidden;
    }

    .divider::after {
        content: "";
        position: absolute;
        top: -70%;
        left: 0;
        width: 100%;
        height: 60%;

        background: linear-gradient(
            transparent,
            #ffffff,
            transparent
        );

        animation: dividerGlow 2.5s ease-in-out infinite;
    }

    @keyframes dividerGlow {
        from {
            top: -70%;
        }

        to {
            top: 120%;
        }
    }

    .labels {
        display: flex;
        justify-content: space-between;
        margin-top: 15px;
        color: #d8b4fe;
        font-size: 12px;
        font-weight: 700;
        letter-spacing: 1px;
    }

    .description {
        margin-top: 22px;
        color: #aaa4c0;
        font-size: 13px;
        line-height: 1.7;
    }

    .ai-badge {
        display: inline-block;
        margin-top: 17px;
        padding: 9px 14px;
        border-radius: 30px;

        background: rgba(168,85,247,.16);
        border: 1px solid rgba(192,132,252,.4);

        color: #e9ddff;
        font-size: 11px;
        font-weight: 700;
        letter-spacing: 1px;

        animation: floatBadge 3s ease-in-out infinite;
    }

    @keyframes floatBadge {
        0%, 100% {
            transform: translateY(0);
        }

        50% {
            transform: translateY(-5px);
        }
    }

    @media(max-width:600px) {

        .hero-card {
            padding: 16px;
        }

        .landscape {
            height: 190px;
        }

        .visual-title {
            font-size: 12px;
        }

    }

    @media(prefers-reduced-motion: reduce) {
        .hero-card,
        .divider::after,
        .ai-badge {
            animation: none;
        }
    }

    </style>
    </head>

    <body>

    <div class="hero-card">

        <div class="visual-title">
            ✨ SEE THE TRANSFORMATION
        </div>

        <div class="landscape">

            <div class="half before">

                <div class="sun"></div>
                <div class="mountain"></div>
                <div class="mountain second"></div>

            </div>

            <div class="divider"></div>

            <div class="half after">

                <div class="sun"></div>
                <div class="mountain"></div>
                <div class="mountain second"></div>

            </div>

        </div>

        <div class="labels">
            <span>GRAYSCALE</span>
            <span>COLOR CONCEPT</span>
        </div>

        <div class="description">
            Discover how artificial intelligence can transform
            grayscale photographs into colorful memories.
            <br><br>
            Powered by the Improved U-Net GAN.
        </div>

        <div class="ai-badge">
            ✨ AI COLORIZATION TECHNOLOGY
        </div>

    </div>

    </body>
    </html>
    """

    components.html(
        hero_visual_html,
        height=440,
        scrolling=False
    )


# ==================================================
# 11. START COLORIZING BUTTON ACTION
# ==================================================

if st.session_state.get("go_to_upload", False):

    st.session_state.go_to_upload = False

    components.html(
        """
        <script>
        window.parent.location.hash = "colorize";
        </script>
        """,
        height=0
    )


# ==================================================
# 12. PROJECT METRICS
# ==================================================

st.write("")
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
# 13. SAMPLE TRANSFORMATION GALLERY
# ==================================================

st.write("")
st.divider()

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
# 14. IMAGE UPLOAD
# ==================================================

st.markdown(
    '<div id="colorize"></div>',
    unsafe_allow_html=True
)

st.write("")
st.divider()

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
# 15. PROCESS UPLOADED IMAGE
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
# 16. GENERATE COLORIZED IMAGE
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
# 17. DISPLAY RESULTS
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
            1600,
            max(
                350,
                int(1500 * original.height / original.width) + 40
            )
        )

        components.html(
            comparison_html,
            height=comparison_height,
            scrolling=False
        )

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
# 18. HOW IT WORKS
# ==================================================

st.markdown(
    '<div id="how-it-works"></div>',
    unsafe_allow_html=True
)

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
# 19. TECHNOLOGY
# ==================================================

st.write("")
st.divider()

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
# 20. PROJECT INFORMATION
# ==================================================

st.markdown(
    '<div id="project-information"></div>',
    unsafe_allow_html=True
)

st.write("")
st.divider()

st.markdown("## 📘 Project Information")

st.caption(
    "Learn about the problem, dataset, GAN architecture, training process "
    "and current scope of ColorizeAI."
)


# ABOUT THE PROJECT

with st.container(border=True):

    st.markdown("### 🎯 About the Project")

    st.write(
        "ColorizeAI is an AI-based image colorization application that predicts "
        "plausible color information for grayscale photographs. It uses a "
        "Generative Adversarial Network (GAN) with an Improved U-Net Generator "
        "to estimate the two chrominance channels of an image."
    )

    st.markdown("**Problem statement**")

    st.write(
        "Black-and-white photographs contain brightness and structural "
        "information but do not contain their original color channels. "
        "Manually colorizing them can be time-consuming. This project explores "
        "deep learning as an approach for automatically predicting color."
    )

    st.markdown("**Project objectives**")

    st.markdown("""
    - Build a model that predicts color channels from grayscale input.
    - Use a GAN framework to train a generator and discriminator.
    - Process images in LAB color space.
    - Provide a web interface to upload, preview, colorize and download images.
    """)


# GAN ARCHITECTURE

with st.container(border=True):

    st.markdown("### 🧠 GAN Architecture")

    arch1, arch2 = st.columns(2)

    with arch1:

        st.markdown("#### Improved U-Net Generator")

        st.write(
            "The generator receives the L (lightness) channel and predicts "
            "the two AB (chrominance) channels. Its encoder extracts image "
            "features, while its decoder reconstructs color information. "
            "Skip connections pass spatial details from encoder layers to "
            "corresponding decoder layers."
        )

    with arch2:

        st.markdown("#### PatchGAN Discriminator")

        st.write(
            "The discriminator evaluates local image patches to distinguish "
            "real LAB color information from generated color information. "
            "Its adversarial feedback helps train the generator to produce "
            "more realistic-looking color predictions."
        )

    st.info(
        "The deployed application loads the trained Improved U-Net Generator. "
        "The discriminator was used during training and is not needed for "
        "the application's image-generation step."
    )


# DATASET AND PREPROCESSING

with st.container(border=True):

    st.markdown("### 🗂️ Dataset & Preprocessing")

    d1, d2, d3 = st.columns(3)

    with d1:
        st.metric("Dataset", "Oxford-IIIT Pet")

    with d2:
        st.metric("Training images", "3,680")

    with d3:
        st.metric("Model input", "128 × 128")

    st.write(
        "The project used the Oxford-IIIT Pet dataset with the trainval split. "
        "Images were converted from RGB to LAB color space for model training."
    )

    st.markdown("""
    **Preprocessing workflow**

    1. Convert the RGB image to LAB color space.
    2. Use the L channel as the grayscale model input.
    3. Normalize L using `(L / 127.5) - 1`.
    4. Normalize AB using `(AB - 128) / 128` during training.
    5. Train the generator to predict AB from L.
    """)

    st.caption(
        "At inference time, the uploaded image is resized proportionally to fit "
        "the 128 × 128 input canvas, with neutral padding where required."
    )


# TRAINING METHODOLOGY

with st.container(border=True):

    st.markdown("### ⚙️ Training Methodology")

    st.write(
        "Training was carried out in two stages: initial U-Net GAN training, "
        "followed by fine-tuning with the Improved U-Net Generator."
    )

    train1, train2 = st.columns(2)

    with train1:

        st.markdown("#### Stage 1 — Original GAN")

        st.markdown("""
        - 10 training epochs
        - U-Net Generator and PatchGAN Discriminator
        - Adam learning rate: 0.0002
        - BCEWithLogits adversarial loss and L1 loss
        """)

    with train2:

        st.markdown("#### Stage 2 — Improved GAN")

        st.markdown("""
        - 10 fine-tuning epochs
        - Improved U-Net Generator
        - Fresh PatchGAN Discriminator
        - Adam learning rate: 0.0001
        - Dropout in selected decoder blocks
        """)

    st.caption(
        "The training configuration used Adam betas of (0.5, 0.999). "
        "The original GAN used an L1 loss weight of 100."
    )


# TRAINING SNAPSHOT

with st.container(border=True):

    st.markdown("### 📊 Training Snapshot")

    st.write(
        "These are the recorded losses from epoch 10 of the improved training "
        "stage. They are training losses, not test accuracy or a universal "
        "image-quality score."
    )

    loss1, loss2, loss3, loss4 = st.columns(4)

    with loss1:
        st.metric("Generator loss", "9.6097")

    with loss2:
        st.metric("Discriminator loss", "0.5354")

    with loss3:
        st.metric("Adversarial loss", "1.2514")

    with loss4:
        st.metric("L1 loss", "0.0836")


# TECHNOLOGIES USED

with st.container(border=True):

    st.markdown("### 🛠️ Technologies Used")

    tech1, tech2, tech3, tech4 = st.columns(4)

    with tech1:
        st.markdown("**Python**")
        st.caption("Programming")

    with tech2:
        st.markdown("**PyTorch**")
        st.caption("GAN training and inference")

    with tech3:
        st.markdown("**OpenCV**")
        st.caption("Image and LAB processing")

    with tech4:
        st.markdown("**Streamlit**")
        st.caption("Web application")

    st.write(
        "The trained generator weights are hosted on Hugging Face and are "
        "downloaded by the application when the model is first loaded."
    )


# SCOPE AND LIMITATIONS

with st.container(border=True):

    st.markdown("### ⚠️ Scope & Limitations")

    st.markdown("""
    - The model was trained using the Oxford-IIIT Pet trainval dataset, so
      performance on unrelated image categories may vary.
    - Colorization is a prediction. The model cannot know the exact original
      colors of a historical photograph from grayscale pixels alone.
    - The network processes a 128 × 128 input, which can limit fine-detail
      recovery in large photographs.
    - Results depend on image quality, subject matter, lighting and patterns
      learned during training.
    """)

    st.caption(
        "ColorizeAI generates plausible colorized results; it does not guarantee "
        "historically accurate colors or restore missing photographic detail."
    )


# ==================================================
# 21. FOOTER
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
