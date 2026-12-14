"""Khmer TTS Studio - Streamlit UI for facebook/mms-tts-khm (Model A) and a fine-tuned copy (Model B)."""
import io
import os
import re
import time
import unicodedata
from pathlib import Path

import numpy as np
import streamlit as st
import torch
from scipy.io import wavfile
from transformers import VitsModel, VitsTokenizer

BASE_DIR = Path(__file__).resolve().parent
MODEL_A_ID = os.getenv("MODEL_A_ID", "facebook/mms-tts-khm")
MODEL_B_PATH = Path(os.getenv("MODEL_B_PATH", str(BASE_DIR / "models" / "mms-tts-khm-finetuned")))
SAMPLE_RATE = 16000
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

EXAMPLES = {
    "Welcome": "សួស្តី សូមស្វាគមន៍មកកាន់ប្រទេសកម្ពុជា",
    "Phnom Penh": "ភ្នំពេញជារាជធានីនៃព្រះរាជាណាចក្រកម្ពុជា",
    "Food": "ខ្ញុំចូលចិត្តញ៉ាំបាយជាមួយត្រីអាំង",
}
MODE_A, MODE_B, MODE_AB = "Model A: Original", "Model B: Fine-tuned", "A/B Side-by-Side"

st.set_page_config(page_title="Khmer TTS Studio", page_icon="🎙️", layout="wide")


# ----------------------------------------------------------------------------- model loading
def model_b_available() -> bool:
    """Checked on every rerun (not cached) so Model B unlocks as soon as files appear."""
    return (MODEL_B_PATH / "config.json").exists() and any(
        (MODEL_B_PATH / f).exists() for f in ("model.safetensors", "pytorch_model.bin")
    )


@st.cache_resource(show_spinner="Loading model...")
def load_bundle(source: str):
    """Returns (model, tokenizer, allowed_chars). `source` is a hub ID or a local directory."""
    tokenizer = VitsTokenizer.from_pretrained(source)
    model = VitsModel.from_pretrained(source).to(DEVICE).eval()
    allowed = {k for k in tokenizer.get_vocab() if len(k) == 1}
    return model, tokenizer, allowed


def get_bundle(which: str):
    if which == "A":
        return load_bundle(MODEL_A_ID)
    try:
        return load_bundle(str(MODEL_B_PATH))
    except OSError:
        # Tokenizer files missing in the fine-tuned folder: reuse Model A's tokenizer.
        model = VitsModel.from_pretrained(str(MODEL_B_PATH)).to(DEVICE).eval()
        _, tok_a, allowed = load_bundle(MODEL_A_ID)
        return model, tok_a, allowed


# ----------------------------------------------------------------------------- text handling
_STRIP = {"\u200b", "\ufeff", "\u2060"}  # zero-width space, BOM, word joiner


def normalize_khmer(text: str, allowed: set) -> str:
    text = unicodedata.normalize("NFC", text or "")
    out = []
    for ch in text:
        if ch in _STRIP:
            continue
        if ch in allowed:
            out.append(ch)
        elif ch.isspace() or unicodedata.category(ch).startswith(("P", "Z")):
            out.append(" ")
        # anything else (unsupported letters, digits, emoji) is dropped
    return re.sub(r"\s+", " ", "".join(out)).strip()


def split_text(text: str, max_chars: int = 180):
    """Split on sentence marks (។ ៕ ? ! .) and newlines, then pack into chunks <= max_chars."""
    pieces = [p.strip() for p in re.split(r"(?<=[។៕?!.])\s*|\n+", text) if p and p.strip()]
    chunks, cur = [], ""
    for p in pieces:
        if len(p) > max_chars:  # very long sentence: break on spaces, else hard-split
            if cur:  # flush earlier sentences first so the order is preserved
                chunks.append(cur); cur = ""
            words = p.split(" ")
            sub = ""
            for w in words:
                while len(w) > max_chars:
                    if sub:
                        chunks.append(sub); sub = ""
                    chunks.append(w[:max_chars]); w = w[max_chars:]
                if len(sub) + len(w) + 1 > max_chars and sub:
                    chunks.append(sub); sub = w
                else:
                    sub = f"{sub} {w}".strip()
            p = sub
        if len(cur) + len(p) + 1 <= max_chars:
            cur = f"{cur} {p}".strip()
        else:
            if cur:
                chunks.append(cur)
            cur = p
    if cur:
        chunks.append(cur)
    return chunks


# ----------------------------------------------------------------------------- synthesis
@torch.no_grad()
def synthesize(bundle, text, seed, speaking_rate, noise_scale, noise_scale_duration):
    model, tokenizer, allowed = bundle
    model.speaking_rate = speaking_rate
    model.noise_scale = noise_scale
    model.noise_scale_duration = noise_scale_duration
    chunks = [normalize_khmer(c, allowed) for c in split_text(text)]
    chunks = [c for c in chunks if c]
    if not chunks:
        return None
    torch.manual_seed(seed)
    if DEVICE == "cuda":
        torch.cuda.manual_seed_all(seed)
    gap = np.zeros(int(0.2 * SAMPLE_RATE), dtype=np.float32)
    parts = []
    for c in chunks:
        inputs = tokenizer(c, return_tensors="pt").to(DEVICE)
        parts.append(model(**inputs).waveform[0].float().cpu().numpy())
        parts.append(gap)
    return np.concatenate(parts[:-1])


def to_wav_bytes(wav: np.ndarray) -> bytes:
    buf = io.BytesIO()
    wavfile.write(buf, SAMPLE_RATE, (np.clip(wav, -1, 1) * 32767).astype(np.int16))
    return buf.getvalue()


def mel_figure(wav: np.ndarray, title: str):
    import librosa
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    mel = librosa.feature.melspectrogram(y=wav.astype(np.float32), sr=SAMPLE_RATE, n_fft=1024,
                                         hop_length=256, win_length=1024, n_mels=80, fmax=8000, power=1.0)
    fig, ax = plt.subplots(figsize=(6, 2.6))
    ax.imshow(np.log(np.clip(mel, 1e-5, None)), origin="lower", aspect="auto")
    ax.set_title(title); ax.set_xlabel("frame"); ax.set_ylabel("mel bin")
    fig.tight_layout()
    return fig


def render_result(label, wav, elapsed, show_mel, key):
    st.subheader(label)
    if wav is None:
        st.warning("Nothing to synthesize: no characters supported by the model's vocabulary.")
        return
    data = to_wav_bytes(wav)
    st.audio(data, format="audio/wav")
    st.caption(f"{len(wav) / SAMPLE_RATE:.2f}s of audio | generated in {elapsed:.2f}s on {DEVICE}")
    st.download_button("Download WAV", data, file_name=f"{key}.wav", mime="audio/wav", key=f"dl_{key}")
    if show_mel:
        fig = mel_figure(wav, label)
        st.pyplot(fig)
        import matplotlib.pyplot as plt
        plt.close(fig)


# ----------------------------------------------------------------------------- UI
st.title("🎙️ Khmer Text-to-Speech Studio")
st.caption("MMS-TTS (VITS) for Khmer, 16 kHz. Compare the original model with your fine-tuned checkpoint.")

has_b = model_b_available()
with st.sidebar:
    st.header("Settings")
    modes = [MODE_A] + ([MODE_B, MODE_AB] if has_b else [])
    mode = st.radio("Mode", modes)
    if not has_b:
        st.info(
            "Model B not found. Save your fine-tuned checkpoint to "
            f"`{MODEL_B_PATH.relative_to(BASE_DIR) if MODEL_B_PATH.is_relative_to(BASE_DIR) else MODEL_B_PATH}` "
            "to unlock Model B and A/B comparison."
        )
    else:
        st.success("Model B detected")
    speaking_rate = st.slider("Speaking rate", 0.5, 1.5, 1.0, 0.05)
    noise_scale = st.slider("Noise scale (variation)", 0.0, 1.0, 0.667, 0.01)
    noise_scale_duration = st.slider("Duration noise", 0.0, 1.5, 0.8, 0.01)
    seed = st.number_input("Random seed", min_value=0, max_value=2**31 - 1, value=42, step=1)
    show_mel = st.checkbox("Show mel-spectrogram", value=False)
    st.caption(f"Device: **{DEVICE}**")

if "text" not in st.session_state:
    st.session_state["text"] = EXAMPLES["Welcome"]


def _set_text(value):
    st.session_state["text"] = value


st.write("Examples:")
for col, (name, sample) in zip(st.columns(len(EXAMPLES)), EXAMPLES.items()):
    col.button(name, on_click=_set_text, args=(sample,), use_container_width=True)

text = st.text_area("Khmer text", key="text", height=140, max_chars=2000)

if st.button("🔊 Synthesize", type="primary"):
    if not text.strip():
        st.warning("Please enter some Khmer text.")
        st.stop()

    jobs = {MODE_A: ["A"], MODE_B: ["B"], MODE_AB: ["A", "B"]}[mode]
    labels = {"A": "Model A (original)", "B": "Model B (fine-tuned)"}
    results = {}
    for which in jobs:
        try:
            bundle = get_bundle(which)
            _, _, allowed = bundle
            t0 = time.perf_counter()
            wav = synthesize(bundle, text, int(seed), speaking_rate, noise_scale, noise_scale_duration)
            results[which] = (wav, time.perf_counter() - t0)
        except Exception as exc:  # surface model/loading errors in the UI
            st.error(f"{labels[which]} failed: {exc}")

    _, _, allowed_a = get_bundle("A")
    cleaned = " ".join(normalize_khmer(c, allowed_a) for c in split_text(text))
    if cleaned.strip() != text.strip():
        with st.expander("Text was normalized before synthesis"):
            st.code(cleaned or "(empty)")

    if results:
        cols = st.columns(len(results))
        for col, (which, (wav, dt)) in zip(cols, results.items()):
            with col:
                render_result(labels[which], wav, dt, show_mel, key=f"model_{which.lower()}")
