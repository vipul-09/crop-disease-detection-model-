import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms, models
from torchvision.transforms.functional import to_pil_image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from PIL import Image
import numpy as np
import io

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="CropGuard – Crop Disease Detector",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# CUSTOM CSS  (earthy-industrial palette)
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;700;800&family=DM+Mono:wght@400;500&display=swap');

:root {
    --bg:        #0f1a0f;
    --surface:   #162116;
    --border:    #2a3d2a;
    --accent:    #6fcf5c;
    --accent2:   #f5c842;
    --danger:    #e05252;
    --text:      #d6e8d0;
    --muted:     #7a9970;
    --radius:    10px;
}

html, body, [class*="css"] { font-family: 'Syne', sans-serif; }

/* Hide default streamlit branding */
#MainMenu, footer, header { visibility: hidden; }

/* Background */
.stApp { background: var(--bg); color: var(--text); }

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: var(--surface);
    border-right: 1px solid var(--border);
}

/* ── Cards ── */
.card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 1.4rem 1.6rem;
    margin-bottom: 1rem;
}

/* ── Hero title ── */
.hero-title {
    font-size: 2.8rem;
    font-weight: 800;
    letter-spacing: -1px;
    color: var(--accent);
    line-height: 1.1;
    margin-bottom: .25rem;
}
.hero-sub {
    font-family: 'DM Mono', monospace;
    font-size: .82rem;
    color: var(--muted);
    letter-spacing: .08em;
    text-transform: uppercase;
}

/* ── Prediction badge ── */
.pred-badge {
    display: inline-block;
    background: var(--accent);
    color: #0f1a0f;
    font-weight: 700;
    font-size: 1.15rem;
    padding: .35rem 1rem;
    border-radius: 999px;
    margin-bottom: .5rem;
}
.conf-text {
    font-family: 'DM Mono', monospace;
    font-size: .85rem;
    color: var(--muted);
}

/* ── Severity bar ── */
.sev-label {
    font-family: 'DM Mono', monospace;
    font-size: .78rem;
    text-transform: uppercase;
    letter-spacing: .07em;
    margin-bottom: .25rem;
}
.sev-bar-bg {
    background: var(--border);
    border-radius: 999px;
    height: 12px;
    overflow: hidden;
}
.sev-bar-fill {
    height: 100%;
    border-radius: 999px;
    transition: width .6s ease;
}

/* ── Top-k probs table ── */
.prob-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: .35rem 0;
    border-bottom: 1px solid var(--border);
    font-size: .88rem;
}
.prob-row:last-child { border-bottom: none; }
.prob-bar {
    height: 6px;
    border-radius: 3px;
    background: var(--accent);
    margin-top: 3px;
}

/* ── Upload zone ── */
[data-testid="stFileUploader"] {
    border: 2px dashed var(--border) !important;
    border-radius: var(--radius) !important;
    background: var(--surface) !important;
}

/* ── Streamlit buttons ── */
.stButton > button {
    background: var(--accent);
    color: #0f1a0f;
    font-family: 'Syne', sans-serif;
    font-weight: 700;
    border: none;
    border-radius: var(--radius);
    padding: .55rem 1.4rem;
    font-size: .95rem;
    transition: opacity .2s;
}
.stButton > button:hover { opacity: .85; }

/* ── Divider ── */
hr { border-color: var(--border); }

/* ── Images: keep crisp ── */
img { border-radius: 8px; }

/* ── Spinner color ── */
.stSpinner > div { border-top-color: var(--accent) !important; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# CLASS NAMES  (PlantVillage 38-class standard)
# ─────────────────────────────────────────────
CLASS_NAMES = [
    "Apple___Apple_scab",
    "Apple___Black_rot",
    "Apple___Cedar_apple_rust",
    "Apple___healthy",
    "Blueberry___healthy",
    "Cherry_(including_sour)___Powdery_mildew",
    "Cherry_(including_sour)___healthy",
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "Corn_(maize)___Common_rust_",
    "Corn_(maize)___Northern_Leaf_Blight",
    "Corn_(maize)___healthy",
    "Grape___Black_rot",
    "Grape___Esca_(Black_Measles)",
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)",
    "Grape___healthy",
    "Orange___Haunglongbing_(Citrus_greening)",
    "Peach___Bacterial_spot",
    "Peach___healthy",
    "Pepper,_bell___Bacterial_spot",
    "Pepper,_bell___healthy",
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Potato___healthy",
    "Raspberry___healthy",
    "Soybean___healthy",
    "Squash___Powdery_mildew",
    "Strawberry___Leaf_scorch",
    "Strawberry___healthy",
    "Tomato___Bacterial_spot",
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___Leaf_Mold",
    "Tomato___Septoria_leaf_spot",
    "Tomato___Spider_mites Two-spotted_spider_mite",
    "Tomato___Target_Spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato___Tomato_mosaic_virus",
    "Tomato___healthy",
]

# Disease severity mapping (heuristic; override with your knowledge)
SEVERITY_MAP = {
    "healthy": ("None", 0.0, "#6fcf5c"),
    "Apple_scab": ("Moderate", 0.55, "#f5c842"),
    "Black_rot": ("Severe", 0.85, "#e05252"),
    "Cedar_apple_rust": ("Moderate", 0.50, "#f5c842"),
    "Powdery_mildew": ("Moderate", 0.60, "#f5c842"),
    "Cercospora_leaf_spot": ("Moderate", 0.55, "#f5c842"),
    "Gray_leaf_spot": ("Moderate", 0.55, "#f5c842"),
    "Common_rust_": ("Moderate", 0.50, "#f5c842"),
    "Northern_Leaf_Blight": ("Severe", 0.75, "#e05252"),
    "Esca_(Black_Measles)": ("Severe", 0.80, "#e05252"),
    "Leaf_blight_(Isariopsis_Leaf_Spot)": ("Moderate", 0.60, "#f5c842"),
    "Haunglongbing_(Citrus_greening)": ("Critical", 0.95, "#e05252"),
    "Bacterial_spot": ("Moderate", 0.65, "#f5c842"),
    "Early_blight": ("Mild", 0.40, "#a8d96e"),
    "Late_blight": ("Severe", 0.85, "#e05252"),
    "Leaf_Mold": ("Mild", 0.35, "#a8d96e"),
    "Septoria_leaf_spot": ("Moderate", 0.58, "#f5c842"),
    "Spider_mites": ("Moderate", 0.52, "#f5c842"),
    "Target_Spot": ("Moderate", 0.60, "#f5c842"),
    "Yellow_Leaf_Curl_Virus": ("Severe", 0.78, "#e05252"),
    "mosaic_virus": ("Moderate", 0.65, "#f5c842"),
    "Leaf_scorch": ("Mild", 0.38, "#a8d96e"),
}

# Disease advice
ADVICE_MAP = {
    "healthy": "✅ Your crop looks healthy! Continue regular monitoring and preventive care.",
    "Apple_scab": "🍏 Apply fungicide (captan/mancozeb) early season. Remove infected leaves. Improve air circulation.",
    "Black_rot": "⚠️ Remove infected fruit and leaves immediately. Apply copper-based fungicide. Avoid overhead watering.",
    "Cedar_apple_rust": "🍎 Apply myclobutanil fungicide. Remove nearby cedar trees if possible. Plant resistant varieties.",
    "Powdery_mildew": "🌿 Apply sulfur-based fungicide. Improve ventilation. Avoid excess nitrogen fertilizer.",
    "Cercospora_leaf_spot": "🌽 Rotate crops. Apply strobilurin fungicide. Plant resistant hybrids.",
    "Common_rust_": "🌽 Apply fungicide (propiconazole) at first sign. Plant rust-resistant varieties.",
    "Northern_Leaf_Blight": "🌽 Apply foliar fungicide. Rotate crops. Use resistant hybrids.",
    "Esca_(Black_Measles)": "🍇 No cure available. Remove infected vines. Apply wound sealants. Improve drainage.",
    "Leaf_blight_(Isariopsis_Leaf_Spot)": "🍇 Apply copper fungicide. Remove infected leaves. Ensure good airflow.",
    "Haunglongbing_(Citrus_greening)": "🍊 No cure. Remove and destroy infected trees immediately. Control psyllid vector with insecticide.",
    "Bacterial_spot": "🫑 Apply copper bactericide. Avoid overhead irrigation. Use disease-free seeds.",
    "Early_blight": "🍅 Apply chlorothalonil fungicide. Remove lower infected leaves. Mulch around plants.",
    "Late_blight": "🥔 Apply mancozeb/chlorothalonil immediately. Destroy infected plants. Do not compost.",
    "Leaf_Mold": "🍅 Improve ventilation in greenhouse. Apply fungicide. Reduce leaf wetness.",
    "Septoria_leaf_spot": "🍅 Apply fungicide (copper/chlorothalonil). Remove infected leaves. Avoid overhead watering.",
    "Spider_mites": "🍅 Apply miticide or insecticidal soap. Increase humidity. Introduce predatory mites.",
    "Target_Spot": "🍅 Apply fungicide. Remove debris. Improve airflow.",
    "Yellow_Leaf_Curl_Virus": "🍅 No cure. Remove infected plants. Control whitefly vector. Use reflective mulch.",
    "mosaic_virus": "🍅 No cure. Remove infected plants. Sanitize tools. Control aphid vector.",
    "Leaf_scorch": "🍓 Ensure adequate watering. Improve soil drainage. Apply fungicide if needed.",
}

def get_severity(class_name: str):
    """Return (label, fraction, color) for a class name."""
    for key, val in SEVERITY_MAP.items():
        if key.lower() in class_name.lower():
            return val
    if "healthy" in class_name.lower():
        return ("None", 0.0, "#6fcf5c")
    return ("Moderate", 0.55, "#f5c842")

def get_advice(class_name: str):
    for key, val in ADVICE_MAP.items():
        if key.lower() in class_name.lower():
            return val
    if "healthy" in class_name.lower():
        return ADVICE_MAP["healthy"]
    return "🌾 Consult a local agronomist for treatment recommendations."

def format_class(name: str):
    plant, condition = name.split("___") if "___" in name else (name, name)
    plant = plant.replace("_", " ").replace("(including sour)", "").strip()
    condition = condition.replace("_", " ").strip()
    return plant, condition

# ─────────────────────────────────────────────
# MODEL LOADER
# ─────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_model(path: str, n_classes: int):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = models.convnext_base(pretrained=False)
    model.classifier[2] = nn.Linear(model.classifier[2].in_features, n_classes)
    state = torch.load(path, map_location=device)
    model.load_state_dict(state)
    model.eval()
    model.to(device)
    return model, device

# ─────────────────────────────────────────────
# TRANSFORMS
# ─────────────────────────────────────────────
preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

inv_normalize = transforms.Normalize(
    mean=[-0.485/0.229, -0.456/0.224, -0.406/0.225],
    std=[1/0.229,       1/0.224,       1/0.225],
)

# ─────────────────────────────────────────────
# GRADCAM
# ─────────────────────────────────────────────
def run_gradcam(model, tensor, pred_idx, device):

    target_layers = [model.features[-1]]

    cam = GradCAM(model=model, target_layers=target_layers)

    input_tensor = tensor.unsqueeze(0).to(device)

    grayscale_cam = cam(input_tensor=input_tensor)[0]

    img = tensor.cpu().permute(1,2,0).numpy()

    # reverse normalization
    img = img * np.array([0.229,0.224,0.225]) + np.array([0.485,0.456,0.406])
    img = np.clip(img,0,1)

    visualization = show_cam_on_image(img, grayscale_cam, use_rgb=True)

    return Image.fromarray((img*255).astype(np.uint8)), visualization
# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="hero-title">🌿 CropGuard</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-sub">AI Disease Diagnostics</div>', unsafe_allow_html=True)
    st.markdown("---")

    model_path = st.text_input(
        "Model path (.pth)",
        value="cropguard_model.pth",
        help="Path to your trained ConvNeXt-Base weights file.",
    )

    n_classes = st.number_input(
        "Number of classes",
        min_value=2, max_value=200, value=38, step=1,
    )

    show_gradcam = st.toggle("Show GradCAM heatmap", value=True)
    top_k = st.slider("Top-K predictions to display", 3, 10, 5)

    st.markdown("---")
    st.markdown(
        '<p style="font-family:\'DM Mono\',monospace;font-size:.75rem;color:#7a9970;">'
        'Powered by ConvNeXt-Base<br>Explainability via Grad-CAM</p>',
        unsafe_allow_html=True,
    )

# ─────────────────────────────────────────────
# LOAD MODEL
# ─────────────────────────────────────────────
model_loaded = False
model, device = None, None

try:
    with st.spinner("Loading model weights…"):
        model, device = load_model(model_path, int(n_classes))
    model_loaded = True
except FileNotFoundError:
    st.warning(
        f"⚠️  Model file `{model_path}` not found. "
        "Please enter the correct path in the sidebar."
    )
except Exception as e:
    st.error(f"Error loading model: {e}")

# ─────────────────────────────────────────────
# MAIN CONTENT
# ─────────────────────────────────────────────
st.markdown('<div class="hero-title">🌿 CropGuard</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="hero-sub">Upload a leaf image → get instant disease diagnosis + Grad-CAM heatmap</div>',
    unsafe_allow_html=True,
)
st.markdown("---")

uploaded = st.file_uploader(
    "Drop a leaf photo here",
    type=["jpg", "jpeg", "png", "webp"],
    label_visibility="collapsed",
)

if uploaded and model_loaded:
    img = Image.open(uploaded).convert("RGB")
    tensor = preprocess(img)

    # ── Inference ──
    with torch.no_grad():
        logits = model(tensor.unsqueeze(0).to(device))
        probs = F.softmax(logits, dim=1)[0].cpu().numpy()

    pred_idx = int(np.argmax(probs))

    # Use the CLASS_NAMES list if sizes match, else generic
    if int(n_classes) == len(CLASS_NAMES):
        names = CLASS_NAMES
    else:
        names = [f"Class_{i}" for i in range(int(n_classes))]

    pred_name = names[pred_idx]
    pred_prob = float(probs[pred_idx])
    plant, condition = format_class(pred_name)
    sev_label, sev_frac, sev_color = get_severity(pred_name)
    advice = get_advice(pred_name)

    top_k_idx = np.argsort(probs)[::-1][:top_k]

    # ─────────────────────────────────────────
    # LAYOUT: Left = images, Right = results
    # ─────────────────────────────────────────
    col_img, col_res = st.columns([1.1, 1], gap="large")

    with col_img:
        if show_gradcam:
            with st.spinner("Generating Grad-CAM…"):
                orig_pil, cam_pil = run_gradcam(model, tensor, pred_idx, device)

            tab1, tab2 = st.tabs(["🔥 Grad-CAM", "📷 Original"])
            with tab1:
                st.image(cam_pil, use_container_width=True, caption="Grad-CAM: highlighted disease regions")
            with tab2:
                st.image(orig_pil, use_container_width=True, caption="Original image")
        else:
            st.image(img, use_container_width=True, caption="Uploaded image")

    with col_res:
        # ── Prediction card ──
        st.markdown(f"""
        <div class="card">
            <div style="font-family:'DM Mono',monospace;font-size:.72rem;color:#7a9970;
                        text-transform:uppercase;letter-spacing:.09em;margin-bottom:.5rem;">
                Crop Identified
            </div>
            <div style="font-size:1.5rem;font-weight:800;color:#d6e8d0;margin-bottom:.15rem;">
                {plant}
            </div>
            <div class="pred-badge">{condition}</div><br>
            <div class="conf-text">Confidence: {pred_prob*100:.1f}%</div>
        </div>
        """, unsafe_allow_html=True)

        # ── Severity card ──
        sev_pct = int(sev_frac * 100)
        st.markdown(f"""
        <div class="card">
            <div class="sev-label">Disease Severity</div>
            <div style="font-size:1.3rem;font-weight:700;color:{sev_color};margin-bottom:.6rem;">
                {sev_label}
            </div>
            <div class="sev-bar-bg">
                <div class="sev-bar-fill"
                     style="width:{sev_pct}%;background:{sev_color};"></div>
            </div>
            <div style="font-family:'DM Mono',monospace;font-size:.75rem;
                        color:#7a9970;margin-top:.4rem;">{sev_pct}% severity index</div>
        </div>
        """, unsafe_allow_html=True)

        # ── Advice card ──
        st.markdown(f"""
        <div class="card">
            <div class="sev-label" style="margin-bottom:.5rem;">Recommended Action</div>
            <div style="font-size:.9rem;line-height:1.6;color:#d6e8d0;">{advice}</div>
        </div>
        """, unsafe_allow_html=True)

        # ── Top-K probabilities ──
        st.markdown(f"""
        <div class="card">
            <div class="sev-label" style="margin-bottom:.5rem;">Top {top_k} Predictions</div>
        """, unsafe_allow_html=True)

        for rank, idx in enumerate(top_k_idx):
            p, c = format_class(names[idx])
            prob_pct = float(probs[idx]) * 100
            bar_w = int(prob_pct)
            highlight = "color:#6fcf5c;font-weight:700;" if rank == 0 else "color:#d6e8d0;"
            st.markdown(f"""
            <div class="prob-row">
                <div style="flex:1;">
                    <div style="{highlight}font-size:.85rem;">{p} – {c}</div>
                    <div class="prob-bar" style="width:{bar_w}%;"></div>
                </div>
                <div style="font-family:'DM Mono',monospace;font-size:.82rem;
                            color:#7a9970;margin-left:1rem;white-space:nowrap;">
                    {prob_pct:.1f}%
                </div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("</div>", unsafe_allow_html=True)

elif not uploaded:
    # ── Empty state ──
    st.markdown("""
    <div class="card" style="text-align:center;padding:3rem 2rem;">
        <div style="font-size:3rem;margin-bottom:1rem;">🌾</div>
        <div style="font-size:1.1rem;font-weight:700;color:#d6e8d0;margin-bottom:.5rem;">
            No image uploaded yet
        </div>
        <div style="font-size:.88rem;color:#7a9970;">
            Upload a clear photo of a plant leaf using the uploader above.<br>
            CropGuard will diagnose the disease and show you exactly where it is.
        </div>
    </div>
    """, unsafe_allow_html=True)