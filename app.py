# ============================================================
#  app.py  —  Main Streamlit Application
#  Complex Random Process Analysis for Communication Systems
#  with Applications to Speech Enhancement
#
#  Team : Navin Kumar PG (24BEC1055)
#         A.P. Anirudh    (24BEC1158)
#         Kailash N H     (24BEC1546)
#  Guide: Dr. Kalaivan K
# ============================================================

import io
import time
import base64
import numpy as np
import streamlit as st
import plotly.graph_objects as go
from scipy import signal
from scipy.io.wavfile import write as wav_write

from speech_engine import transcribe_audio, summarize_text, load_audio_file

# ──────────────────────────────────────────────────────────────
#  PAGE CONFIGURATION  (must be FIRST Streamlit call)
# ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Complex Random Process Analysis",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ──────────────────────────────────────────────────────────────
#  VIT NAVY-BLUE & GOLD THEME  (CSS)
# ──────────────────────────────────────────────────────────────
THEME_CSS = """
<style>
/* ── Google Font ── */
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;500;600;700;800&display=swap');

/* ── Global reset ── */
html, body, [class*="css"] {
    font-family: 'Poppins', sans-serif !important;
}

/* ── Background ── */
.stApp {
    background: linear-gradient(135deg, #0a0f2e 0%, #0d1b4b 50%, #071028 100%);
    min-height: 100vh;
}

/* ── Hide default Streamlit chrome ── */
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding-top: 1rem !important; max-width: 1200px; }

/* ── Page card wrapper ── */
.page-card {
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(212,175,55,0.25);
    border-radius: 16px;
    padding: 2.5rem;
    margin-bottom: 1.5rem;
    backdrop-filter: blur(10px);
}

/* ── Logo/Header banner ── */
.hero-banner {
    background: linear-gradient(90deg, #0d1b4b, #1a2a7a, #0d1b4b);
    border: 2px solid #d4af37;
    border-radius: 16px;
    padding: 2.5rem 2rem;
    text-align: center;
    margin-bottom: 2rem;
}
.hero-banner h1 {
    color: #d4af37;
    font-size: 1.9rem;
    font-weight: 800;
    text-shadow: 0 0 20px rgba(212,175,55,0.5);
    margin: 0 0 0.3rem 0;
}
.hero-banner p {
    color: #aac4ff;
    font-size: 0.95rem;
    margin: 0;
}

/* ── Section heading ── */
.section-title {
    color: #d4af37;
    font-size: 1.3rem;
    font-weight: 700;
    border-left: 4px solid #d4af37;
    padding-left: 0.75rem;
    margin-bottom: 1rem;
}

/* ── Gold button ── */
.stButton > button {
    background: linear-gradient(135deg, #d4af37, #f0c040) !important;
    color: #0a0f2e !important;
    font-weight: 700 !important;
    border: none !important;
    border-radius: 10px !important;
    padding: 0.6rem 2rem !important;
    font-size: 1rem !important;
    cursor: pointer !important;
    transition: transform 0.2s, box-shadow 0.2s !important;
    box-shadow: 0 4px 15px rgba(212,175,55,0.4) !important;
}
.stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 6px 25px rgba(212,175,55,0.6) !important;
}

/* ── Info / metric cards ── */
.metric-card {
    background: rgba(212,175,55,0.08);
    border: 1px solid rgba(212,175,55,0.35);
    border-radius: 12px;
    padding: 1.2rem 1rem;
    text-align: center;
}
.metric-card .value {
    font-size: 2rem;
    font-weight: 800;
    color: #d4af37;
}
.metric-card .label {
    font-size: 0.8rem;
    color: #aac4ff;
    margin-top: 0.2rem;
}

/* ── Text box for transcription ── */
.transcript-box {
    background: rgba(255,255,255,0.05);
    border: 1px solid rgba(212,175,55,0.2);
    border-radius: 10px;
    padding: 1rem;
    color: #e0e7ff;
    font-size: 0.9rem;
    min-height: 100px;
    white-space: pre-wrap;
}

/* ── Step pill ── */
.step-pill {
    display: inline-block;
    background: rgba(212,175,55,0.15);
    border: 1px solid #d4af37;
    color: #d4af37;
    border-radius: 20px;
    padding: 0.2rem 0.8rem;
    font-size: 0.8rem;
    font-weight: 600;
    margin-bottom: 0.5rem;
}

/* ── Math formula block ── */
.math-block {
    background: rgba(10,15,46,0.8);
    border-left: 4px solid #d4af37;
    border-radius: 8px;
    padding: 1rem 1.5rem;
    color: #f0e68c;
    font-family: 'Courier New', monospace;
    font-size: 0.95rem;
    margin: 0.6rem 0;
}

/* ── Team card ── */
.team-card {
    background: rgba(212,175,55,0.07);
    border: 1px solid rgba(212,175,55,0.2);
    border-radius: 12px;
    padding: 1rem;
    text-align: center;
    color: #e0e7ff;
}
.team-card .name  { font-weight: 600; color: #d4af37; font-size: 0.95rem; }
.team-card .roll  { font-size: 0.78rem; color: #aac4ff; }

/* ── Progress bar override ── */
.stProgress > div > div > div { background: #d4af37 !important; }

/* ── File uploader ── */
[data-testid="stFileUploader"] {
    border: 2px dashed rgba(212,175,55,0.4) !important;
    border-radius: 12px !important;
    background: rgba(212,175,55,0.04) !important;
}

/* ── Scrollbar ── */
::-webkit-scrollbar       { width: 6px; }
::-webkit-scrollbar-track { background: #0a0f2e; }
::-webkit-scrollbar-thumb { background: #d4af37; border-radius: 3px; }

/* ── Paragraph text ── */
p, li { color: #cdd6f4; }
label { color: #aac4ff !important; }
</style>
"""
st.markdown(THEME_CSS, unsafe_allow_html=True)

# ──────────────────────────────────────────────────────────────
#  SESSION STATE INITIALISATION
# ──────────────────────────────────────────────────────────────
DEFAULTS = {
    "page"           : 1,
    "audio_array"    : None,
    "sample_rate"    : 16000,
    "noisy_signal"   : None,
    "clean_signal"   : None,
    "snr_noisy"      : None,
    "snr_clean"      : None,
    "mse"            : None,
    "text_noisy"     : "",
    "text_clean"     : "",
    "summary"        : "",
    "file_name"      : "",
}
for k, v in DEFAULTS.items():
    if k not in st.session_state:
        st.session_state[k] = v


# ──────────────────────────────────────────────────────────────
#  NAVIGATION HELPERS
# ──────────────────────────────────────────────────────────────
def go_to(page: int):
    st.session_state.page = page
    st.rerun()


def nav_bar():
    """Render navigation progress indicators."""
    labels = ["Welcome", "Docs", "Upload", "Processing", "Results"]
    cols   = st.columns(5)
    for i, (col, lbl) in enumerate(zip(cols, labels), start=1):
        active = i == st.session_state.page
        done   = i < st.session_state.page
        if active:
            col.markdown(
                f'<div style="text-align:center;color:#d4af37;font-weight:700;'
                f'border-bottom:3px solid #d4af37;padding-bottom:4px;">● {lbl}</div>',
                unsafe_allow_html=True,
            )
        elif done:
            col.markdown(
                f'<div style="text-align:center;color:#4ade80;font-size:0.85rem;">✓ {lbl}</div>',
                unsafe_allow_html=True,
            )
        else:
            col.markdown(
                f'<div style="text-align:center;color:#4a5568;font-size:0.85rem;">○ {lbl}</div>',
                unsafe_allow_html=True,
            )
    st.markdown("<hr style='border-color:rgba(212,175,55,0.2);margin:0.5rem 0 1.5rem 0;'>",
                unsafe_allow_html=True)


# ──────────────────────────────────────────────────────────────
#  DSP FUNCTIONS
# ──────────────────────────────────────────────────────────────
def add_awgn(signal_array: np.ndarray, snr_db: float = 5.0) -> np.ndarray:
    """Add AWGN noise at a specified SNR (dB) to produce x(t)."""
    signal_power = np.mean(signal_array ** 2)
    snr_linear   = 10 ** (snr_db / 10)
    noise_power  = signal_power / snr_linear
    noise        = np.random.normal(0, np.sqrt(noise_power), signal_array.shape)
    return signal_array + noise


def butterworth_lpf(noisy: np.ndarray,
                    sample_rate: int,
                    cutoff_hz: float = 3400.0,
                    order: int = 4) -> np.ndarray:
    """Apply 4th-order Butterworth LPF to strip high-frequency AWGN → y(t)."""
    nyq  = 0.5 * sample_rate
    norm = cutoff_hz / nyq
    norm = min(norm, 0.99)          # must be strictly < 1
    b, a = signal.butter(order, norm, btype="low", analog=False)
    return signal.filtfilt(b, a, noisy)


def compute_snr(clean: np.ndarray, noisy: np.ndarray) -> float:
    """SNR in dB = 10 * log10(P_signal / P_noise)."""
    noise = noisy - clean
    p_sig = np.mean(clean ** 2)
    p_noi = np.mean(noise ** 2)
    if p_noi == 0:
        return float("inf")
    return 10 * np.log10(p_sig / p_noi)


def compute_mse(arr1: np.ndarray, arr2: np.ndarray) -> float:
    return float(np.mean((arr1 - arr2) ** 2))


def array_to_wav_download(arr: np.ndarray, sr: int) -> bytes:
    """Return WAV bytes for a float array (used for download buttons)."""
    pcm = (arr / np.max(np.abs(arr)) * 32767).astype(np.int16)
    buf = io.BytesIO()
    wav_write(buf, sr, pcm)
    return buf.getvalue()


# ──────────────────────────────────────────────────────────────
#  PAGE 1 — WELCOME / LANDING
# ──────────────────────────────────────────────────────────────
def page_welcome():
    nav_bar()

    st.markdown("""
    <div class="hero-banner">
        <h1>📡 Complex Random Process Analysis</h1>
        <h1 style="font-size:1.2rem;margin-top:0.2rem;">for Communication Systems</h1>
        <p>with Applications to Speech Enhancement using AWGN Modelling & AI Summarization</p>
    </div>
    """, unsafe_allow_html=True)

    # SDG badges
    sdgs = [("🏥", "SDG 3", "Good Health & Well-being"),
            ("📚", "SDG 4", "Quality Education"),
            ("🏭", "SDG 9", "Innovation & Infrastructure"),
            ("⚖️", "SDG 10", "Reduced Inequalities")]
    cols = st.columns(4)
    for col, (icon, code, desc) in zip(cols, sdgs):
        col.markdown(f"""
        <div class="metric-card">
            <div style="font-size:2rem;">{icon}</div>
            <div class="value" style="font-size:1rem;">{code}</div>
            <div class="label">{desc}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Project description
    st.markdown('<div class="page-card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">🎯 Project Overview</div>', unsafe_allow_html=True)
    st.markdown("""
    <p>
    This application models a complete digital communication pipeline using the mathematics of
    <b style="color:#d4af37;">Wide-Sense Stationary (WSS) random processes</b>. A deterministic
    voice signal is amplitude-modulated, transmitted through an <b style="color:#d4af37;">AWGN channel</b>
    (simulating real-world noise), and recovered at the receiver using a
    <b style="color:#d4af37;">4th-order Butterworth Low-Pass Filter</b>.
    </p>
    <p>
    Beyond classical DSP, the system integrates an <b style="color:#d4af37;">AI Speech Recognition</b>
    engine that transcribes both the noisy signal x(t) and the enhanced signal y(t), visually proving
    the filter's efficacy. An <b style="color:#d4af37;">NLP Summarizer</b> then distils the recovered
    speech into a concise, meaningful sentence.
    </p>
    """, unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

    # Team members
    st.markdown('<div class="page-card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">👨‍💻 Team Members</div>', unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    members = [
        ("Navin Kumar PG", "24BEC1055"),
        ("A.P. Anirudh",   "24BEC1158"),
        ("Kailash N H",    "24BEC1546"),
        ("Dr. Kalaivan K", "Faculty Guide"),
    ]
    for col, (name, roll) in zip([c1, c2, c3, c4], members):
        col.markdown(f"""
        <div class="team-card">
            <div class="name">{name}</div>
            <div class="roll">{roll}</div>
        </div>""", unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    col_btn = st.columns([3, 2, 3])[1]
    col_btn.button("Continue to Documentation →", on_click=go_to, args=(2,), use_container_width=True)


# ──────────────────────────────────────────────────────────────
#  PAGE 2 — DOCUMENTATION
# ──────────────────────────────────────────────────────────────
def page_docs():
    nav_bar()
    st.markdown('<div class="hero-banner"><h1>📄 Mathematical Theory & Documentation</h1></div>',
                unsafe_allow_html=True)

    # --- Theory sections ---
    sections = [
        ("1️⃣  Transmitter & Modulation",
         "The deterministic voice signal v(t) is amplitude-modulated before transmission. "
         "The modulation index μ controls the depth of modulation alongside the frequency constant kₐ.",
         "s(t)  =  Ac · [1 + μ · v(t)] · cos(2πfct)"),

        ("2️⃣  AWGN Channel",
         "As the modulated signal travels through the communication channel, it is corrupted by "
         "stochastic Additive White Gaussian Noise n(t) ~ N(0, σ²).",
         "n(t)  ~  N(0, σ²)         Power Spectral Density: Sₙ(f) = N₀/2"),

        ("3️⃣  Received Signal  x(t)",
         "The noisy signal arriving at the receiver is the superposition of the pure signal and noise.",
         "x(t)  =  s(t)  +  n(t)"),

        ("4️⃣  Butterworth LPF → y(t)",
         "A 4th-order digital Butterworth Low-Pass Filter strips high-frequency stochastic noise "
         "to recover the demodulated enhanced signal y(t).",
         "|H(jΩ)|²  =  1 / [1 + (Ω/Ωc)^(2N)]     where N = 4"),

        ("5️⃣  Performance Metrics",
         "The system evaluates filter performance using SNR (Signal-to-Noise Ratio) and "
         "MSE (Mean Square Error) before and after filtering.",
         "SNR(dB) = 10·log₁₀(P_signal / P_noise)\n"
         "MSE     = (1/N) · Σ [x(t) - y(t)]²"),
    ]

    for title, desc, formula in sections:
        st.markdown('<div class="page-card">', unsafe_allow_html=True)
        st.markdown(f'<div class="section-title">{title}</div>', unsafe_allow_html=True)
        st.markdown(f'<p>{desc}</p>', unsafe_allow_html=True)
        st.markdown(f'<div class="math-block">{formula}</div>', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

    # AI module section
    st.markdown('<div class="page-card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">🤖 AI Speech & NLP Module</div>', unsafe_allow_html=True)
    st.markdown("""
    <p><b style="color:#d4af37;">Dual Transcription:</b> The backend feeds both x(t) and y(t) into the
    Google Web Speech ASR engine. x(t) typically fails due to AWGN distortion; y(t) succeeds,
    physically proving filtering efficacy.</p>
    <p><b style="color:#d4af37;">LSA Summarization:</b> The recovered transcription is passed through
    a Latent Semantic Analysis (LSA) extractive summarizer, condensing spoken words into
    a concise, semantically rich sentence.</p>
    """, unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)
    c1.button("← Back to Welcome",    on_click=go_to, args=(1,), use_container_width=True)
    c3.button("Proceed to Upload →",  on_click=go_to, args=(3,), use_container_width=True)


# ──────────────────────────────────────────────────────────────
#  PAGE 3 — UPLOAD / INPUT
# ──────────────────────────────────────────────────────────────
def page_upload():
    nav_bar()
    st.markdown('<div class="hero-banner"><h1>🎙️ Upload Your Audio Signal</h1><p>Accepts .wav or .mp3 files</p></div>',
                unsafe_allow_html=True)

    st.markdown('<div class="page-card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">📁 Audio File Upload</div>', unsafe_allow_html=True)

    uploaded = st.file_uploader(
        "Drag & Drop or Browse your audio file",
        type=["wav", "mp3"],
        help="Upload a clear speech recording (.wav recommended). The system will simulate AWGN noise."
    )

    if uploaded:
        st.success(f"✅ File received: **{uploaded.name}** ({uploaded.size / 1024:.1f} KB)")
        st.session_state.file_name = uploaded.name

        # Noise configuration
        st.markdown('<div class="section-title" style="margin-top:1rem;">⚙️ Noise Parameters</div>',
                    unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        snr_in = c1.slider("Input SNR (dB) — controls AWGN severity", 0, 20, 5,
                           help="Lower = more noise (harder for ASR)")
        cutoff = c2.slider("LPF Cutoff Frequency (Hz)", 1000, 8000, 3400, step=200,
                           help="Higher cutoff retains more speech content")

        col_space, col_btn, _ = st.columns([1, 2, 1])
        if col_btn.button("🚀 Start Processing", use_container_width=True):
            with st.spinner("Loading audio..."):
                uploaded.seek(0)
                audio_arr, sr = load_audio_file(uploaded)
                st.session_state.audio_array  = audio_arr
                st.session_state.sample_rate  = sr
                st.session_state.snr_input    = snr_in
                st.session_state.cutoff_hz    = cutoff
            go_to(4)

    st.markdown('</div>', unsafe_allow_html=True)

    c1, _, c3 = st.columns([2, 4, 2])
    c1.button("← Back", on_click=go_to, args=(2,), use_container_width=True)


# ──────────────────────────────────────────────────────────────
#  PAGE 4 — PROCESSING (Loading screen)
# ──────────────────────────────────────────────────────────────
def page_processing():
    nav_bar()
    st.markdown('<div class="hero-banner"><h1>⚙️ Processing Pipeline Active</h1><p>Please wait while the system analyses your signal...</p></div>',
                unsafe_allow_html=True)

    steps = [
        ("📥 Intercepting audio signal...",             0.10),
        ("📡 Applying AWGN channel noise model...",     0.30),
        ("🔬 Running Butterworth LPF (4th order)...",   0.55),
        ("📊 Calculating SNR & MSE metrics...",         0.70),
        ("🎤 Transcribing x(t) via Google ASR...",      0.80),
        ("✨ Transcribing y(t) via Google ASR...",       0.90),
        ("🧠 Running LSA NLP Summarizer...",            0.97),
        ("✅ Pipeline complete!",                        1.00),
    ]

    progress_bar  = st.progress(0)
    status_text   = st.empty()
    step_display  = st.empty()

    try:
        audio = st.session_state.audio_array
        sr    = st.session_state.sample_rate
        snr_in  = st.session_state.get("snr_input", 5)
        cutoff  = st.session_state.get("cutoff_hz", 3400)

        # ── Step 1-2: Add AWGN ──────────────────────────
        status_text.markdown(
            f'<p style="color:#aac4ff;text-align:center;">{steps[0][0]}</p>',
            unsafe_allow_html=True)
        progress_bar.progress(steps[0][1])
        time.sleep(0.4)

        status_text.markdown(
            f'<p style="color:#aac4ff;text-align:center;">{steps[1][0]}</p>',
            unsafe_allow_html=True)
        noisy = add_awgn(audio, snr_db=snr_in)
        st.session_state.noisy_signal = noisy
        progress_bar.progress(steps[1][1])
        time.sleep(0.4)

        # ── Step 3: Filter ──────────────────────────────
        status_text.markdown(
            f'<p style="color:#aac4ff;text-align:center;">{steps[2][0]}</p>',
            unsafe_allow_html=True)
        clean = butterworth_lpf(noisy, sr, cutoff_hz=float(cutoff))
        st.session_state.clean_signal = clean
        progress_bar.progress(steps[2][1])
        time.sleep(0.4)

        # ── Step 4: Metrics ─────────────────────────────
        status_text.markdown(
            f'<p style="color:#aac4ff;text-align:center;">{steps[3][0]}</p>',
            unsafe_allow_html=True)
        st.session_state.snr_noisy = compute_snr(audio, noisy)
        st.session_state.snr_clean = compute_snr(audio, clean)
        st.session_state.mse       = compute_mse(noisy, clean)
        progress_bar.progress(steps[3][1])
        time.sleep(0.4)

        # ── Step 5: ASR on noisy ────────────────────────
        status_text.markdown(
            f'<p style="color:#aac4ff;text-align:center;">{steps[4][0]}</p>',
            unsafe_allow_html=True)
        st.session_state.text_noisy = transcribe_audio(noisy, sr, label="noisy")
        progress_bar.progress(steps[4][1])
        time.sleep(0.3)

        # ── Step 6: ASR on clean ────────────────────────
        status_text.markdown(
            f'<p style="color:#aac4ff;text-align:center;">{steps[5][0]}</p>',
            unsafe_allow_html=True)
        st.session_state.text_clean = transcribe_audio(clean, sr, label="clean")
        progress_bar.progress(steps[5][1])
        time.sleep(0.3)

        # ── Step 7: Summarize ───────────────────────────
        status_text.markdown(
            f'<p style="color:#aac4ff;text-align:center;">{steps[6][0]}</p>',
            unsafe_allow_html=True)
        st.session_state.summary = summarize_text(st.session_state.text_clean)
        progress_bar.progress(steps[6][1])
        time.sleep(0.4)

        # ── Done ────────────────────────────────────────
        progress_bar.progress(1.0)
        status_text.markdown(
            '<p style="color:#4ade80;text-align:center;font-weight:700;font-size:1.1rem;">✅ All stages complete!</p>',
            unsafe_allow_html=True)
        time.sleep(0.8)
        go_to(5)

    except Exception as err:
        st.error(f"❌ Pipeline error: {err}")
        st.button("← Go back and retry", on_click=go_to, args=(3,))


# ──────────────────────────────────────────────────────────────
#  PAGE 5 — RESULTS DASHBOARD
# ──────────────────────────────────────────────────────────────
def page_results():
    nav_bar()
    st.markdown('<div class="hero-banner"><h1>📊 Analytics & Results Dashboard</h1></div>',
                unsafe_allow_html=True)

    snr_noisy = st.session_state.snr_noisy
    snr_clean = st.session_state.snr_clean
    mse       = st.session_state.mse
    audio     = st.session_state.audio_array
    noisy     = st.session_state.noisy_signal
    clean     = st.session_state.clean_signal
    sr        = st.session_state.sample_rate

    # ── (A) Metrics ───────────────────────────────────────────
    st.markdown('<div class="section-title">📈 Performance Metrics</div>', unsafe_allow_html=True)
    improvement = snr_clean - snr_noisy if (snr_noisy and snr_clean) else 0

    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(f"""<div class="metric-card">
        <div class="value">{snr_noisy:.2f} dB</div>
        <div class="label">SNR of x(t) — Noisy Input</div>
    </div>""", unsafe_allow_html=True)

    c2.markdown(f"""<div class="metric-card">
        <div class="value" style="color:#4ade80;">{snr_clean:.2f} dB</div>
        <div class="label">SNR of y(t) — Filtered Output</div>
    </div>""", unsafe_allow_html=True)

    c3.markdown(f"""<div class="metric-card">
        <div class="value" style="color:#fb923c;">{mse:.6f}</div>
        <div class="label">MSE — x(t) vs y(t)</div>
    </div>""", unsafe_allow_html=True)

    c4.markdown(f"""<div class="metric-card">
        <div class="value" style="color:#a78bfa;">+{improvement:.2f} dB</div>
        <div class="label">SNR Improvement</div>
    </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── (B) Waveform Plot ─────────────────────────────────────
    st.markdown('<div class="section-title">📉 Signal Waveform Comparison</div>', unsafe_allow_html=True)

    # Downsample for performance (max 4000 points)
    step  = max(1, len(audio) // 4000)
    t_arr = np.arange(0, len(audio), step) / sr

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=t_arr, y=noisy[::step],
        name="x(t) — Noisy",
        line=dict(color="#ef4444", width=1),
        opacity=0.8,
    ))
    fig.add_trace(go.Scatter(
        x=t_arr, y=clean[::step],
        name="y(t) — Filtered",
        line=dict(color="#4ade80", width=1.5),
    ))
    fig.add_trace(go.Scatter(
        x=t_arr, y=audio[::step],
        name="Original",
        line=dict(color="#d4af37", width=1, dash="dot"),
        opacity=0.6,
    ))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(10,15,46,0.6)",
        font=dict(color="#e0e7ff", family="Poppins"),
        legend=dict(bgcolor="rgba(0,0,0,0)", bordercolor="#d4af37", borderwidth=1),
        xaxis=dict(title="Time (s)", gridcolor="rgba(255,255,255,0.07)", color="#aac4ff"),
        yaxis=dict(title="Amplitude", gridcolor="rgba(255,255,255,0.07)", color="#aac4ff"),
        margin=dict(l=40, r=20, t=20, b=40),
        height=350,
    )
    st.plotly_chart(fig, use_container_width=True)

    # ── (C) Frequency Spectrum ────────────────────────────────
    st.markdown('<div class="section-title">🌊 Frequency Spectrum (FFT)</div>', unsafe_allow_html=True)
    n_fft    = min(len(noisy), 8192)
    freqs    = np.fft.rfftfreq(n_fft, d=1.0/sr)
    mag_noisy = np.abs(np.fft.rfft(noisy[:n_fft]))
    mag_clean = np.abs(np.fft.rfft(clean[:n_fft]))

    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(x=freqs, y=20*np.log10(mag_noisy + 1e-9),
                              name="x(t) Spectrum", line=dict(color="#ef4444", width=1)))
    fig2.add_trace(go.Scatter(x=freqs, y=20*np.log10(mag_clean + 1e-9),
                              name="y(t) Spectrum", line=dict(color="#4ade80", width=1.5)))
    fig2.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(10,15,46,0.6)",
        font=dict(color="#e0e7ff"),
        xaxis=dict(title="Frequency (Hz)", gridcolor="rgba(255,255,255,0.07)", color="#aac4ff"),
        yaxis=dict(title="Magnitude (dB)", gridcolor="rgba(255,255,255,0.07)", color="#aac4ff"),
        legend=dict(bgcolor="rgba(0,0,0,0)", bordercolor="#d4af37", borderwidth=1),
        margin=dict(l=40, r=20, t=20, b=40),
        height=300,
    )
    st.plotly_chart(fig2, use_container_width=True)

    # ── (D) Transcription Comparison ─────────────────────────
    st.markdown('<div class="section-title">🎤 AI Speech Transcription Comparison</div>',
                unsafe_allow_html=True)
    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown("**🔴 From x(t) — Noisy Signal**")
        st.markdown(f'<div class="transcript-box">{st.session_state.text_noisy}</div>',
                    unsafe_allow_html=True)

    with col_b:
        st.markdown("**🟢 From y(t) — Filtered Signal**")
        st.markdown(f'<div class="transcript-box">{st.session_state.text_clean}</div>',
                    unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="section-title">🧠 AI NLP Summary</div>', unsafe_allow_html=True)
    st.markdown(f"""
    <div class="math-block" style="font-family:Poppins,sans-serif;font-size:1rem;color:#e0e7ff;
         border-left:4px solid #a78bfa;">
        💡 {st.session_state.summary}
    </div>""", unsafe_allow_html=True)

    # ── (E) Downloads ─────────────────────────────────────────
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="section-title">⬇️ Download Results</div>', unsafe_allow_html=True)

    # Build text report
    report = f"""
=============================================================
  COMPLEX RANDOM PROCESS ANALYSIS — RESULTS REPORT
  File: {st.session_state.file_name}
=============================================================

── PERFORMANCE METRICS ──────────────────────────────────────
  SNR of x(t)  [Noisy Input]   : {snr_noisy:.4f} dB
  SNR of y(t)  [Filtered Out]  : {snr_clean:.4f} dB
  SNR Improvement               : +{improvement:.4f} dB
  MSE [x(t) vs y(t)]           : {mse:.8f}

── TRANSCRIPTION — x(t) Noisy ───────────────────────────────
{st.session_state.text_noisy}

── TRANSCRIPTION — y(t) Filtered ────────────────────────────
{st.session_state.text_clean}

── AI NLP SUMMARY ───────────────────────────────────────────
{st.session_state.summary}

── SYSTEM PARAMETERS ────────────────────────────────────────
  Filter    : 4th-order Butterworth LPF
  Cutoff    : {st.session_state.get('cutoff_hz', 3400)} Hz
  Noise SNR : {st.session_state.get('snr_input', 5)} dB (simulated AWGN)
  Sample Rate: {sr} Hz

── TEAM ─────────────────────────────────────────────────────
  Navin Kumar PG  (24BEC1055)
  A.P. Anirudh    (24BEC1158)
  Kailash N H     (24BEC1546)
  Guide: Dr. Kalaivan K
=============================================================
"""
    d1, d2, d3 = st.columns(3)

    d1.download_button(
        "📄 Download Text Report",
        data=report,
        file_name="results_report.txt",
        mime="text/plain",
        use_container_width=True,
    )
    d2.download_button(
        "🔊 Download Filtered Audio",
        data=array_to_wav_download(clean, sr),
        file_name="filtered_y(t).wav",
        mime="audio/wav",
        use_container_width=True,
    )
    d3.download_button(
        "🔊 Download Noisy Audio",
        data=array_to_wav_download(noisy, sr),
        file_name="noisy_x(t).wav",
        mime="audio/wav",
        use_container_width=True,
    )

    st.markdown("<br>", unsafe_allow_html=True)
    st.button("🔄 Analyse Another File", on_click=lambda: [
        st.session_state.update(DEFAULTS), go_to(1)
    ], use_container_width=False)


# ──────────────────────────────────────────────────────────────
#  MAIN ROUTER
# ──────────────────────────────────────────────────────────────
PAGE_MAP = {
    1: page_welcome,
    2: page_docs,
    3: page_upload,
    4: page_processing,
    5: page_results,
}

PAGE_MAP.get(st.session_state.page, page_welcome)()
