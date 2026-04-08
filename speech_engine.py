# ============================================================
#  speech_engine.py
#  Speech Recognition + NLP Summarization Engine
#  Project: Complex Random Process Analysis
#  Team: Navin Kumar PG | A.P. Anirudh | Kailash N H
# ============================================================

import io
import os
import tempfile
import numpy as np
import speech_recognition as sr
from pydub import AudioSegment

# ── Sumy (extractive summarizer) ──────────────────────────────
from sumy.parsers.plaintext import PlaintextParser
from sumy.nlp.tokenizers import Tokenizer
from sumy.summarizers.lsa import LsaSummarizer
from sumy.nlp.stemmers import Stemmer
from sumy.utils import get_stop_words
import nltk

# Download required NLTK data (runs only once)
def _ensure_nltk():
    for pkg in ["punkt", "punkt_tab", "stopwords"]:
        try:
            nltk.data.find(f"tokenizers/{pkg}")
        except LookupError:
            try:
                nltk.download(pkg, quiet=True)
            except Exception:
                pass

_ensure_nltk()


# ─────────────────────────────────────────────────────────────
#  Helper: numpy float array  →  16-bit PCM WAV bytes
# ─────────────────────────────────────────────────────────────
def _array_to_wav_bytes(audio_array: np.ndarray, sample_rate: int = 16000) -> bytes:
    """
    Converts a float64 numpy array (values in [-1, 1]) to 16-bit PCM WAV bytes.
    Clips and scales the signal before conversion to prevent overflow.
    """
    # Normalise to [-1, 1]
    max_val = np.max(np.abs(audio_array))
    if max_val > 0:
        normalised = audio_array / max_val
    else:
        normalised = audio_array

    # Scale to int16 range
    pcm_data = (normalised * 32767).astype(np.int16)

    # Write to an in-memory WAV buffer using scipy
    from scipy.io.wavfile import write as wav_write
    buf = io.BytesIO()
    wav_write(buf, sample_rate, pcm_data)
    buf.seek(0)
    return buf.read()


# ─────────────────────────────────────────────────────────────
#  Core Function 1: Transcribe Audio Array
# ─────────────────────────────────────────────────────────────
def transcribe_audio(audio_array: np.ndarray,
                     sample_rate: int = 16000,
                     label: str = "signal") -> str:
    """
    Accepts a numpy float array representing audio.
    Returns transcribed text string using Google Web Speech API.
    Returns an error/unintelligible message if transcription fails.

    Parameters
    ----------
    audio_array  : 1-D numpy float64 array
    sample_rate  : sampling rate in Hz (default 16000)
    label        : identifier for logging ('noisy' | 'clean')

    Returns
    -------
    str : transcribed text or error description
    """
    recognizer = sr.Recognizer()

    try:
        wav_bytes = _array_to_wav_bytes(audio_array, sample_rate)

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp.write(wav_bytes)
            tmp_path = tmp.name

        with sr.AudioFile(tmp_path) as source:
            audio_data = recognizer.record(source)

        text = recognizer.recognize_google(audio_data)
        os.unlink(tmp_path)
        return text

    except sr.UnknownValueError:
        return "[ASR Error] Google Speech API could not understand the audio — " \
               "likely due to heavy AWGN distortion."
    except sr.RequestError as e:
        return f"[Network Error] Could not connect to Google Speech API: {e}"
    except Exception as e:
        return f"[Unexpected Error] {str(e)}"


# ─────────────────────────────────────────────────────────────
#  Core Function 2: Extractive NLP Summarization
# ─────────────────────────────────────────────────────────────
def summarize_text(text: str,
                   language: str = "english",
                   sentences_count: int = 2) -> str:
    """
    Applies LSA (Latent Semantic Analysis) extractive summarization
    to produce a concise summary of the transcribed text.

    Parameters
    ----------
    text            : raw transcribed string from y(t)
    language        : language for stop-words (default 'english')
    sentences_count : number of summary sentences to extract

    Returns
    -------
    str : summarized text
    """
    if not text or text.startswith("["):
        return "⚠️ Summarization skipped — no valid transcription available."

    try:
        parser    = PlaintextParser.from_string(text, Tokenizer(language))
        stemmer   = Stemmer(language)
        summarizer = LsaSummarizer(stemmer)
        summarizer.stop_words = get_stop_words(language)

        summary_sentences = summarizer(parser.document, sentences_count)
        summary = " ".join(str(s) for s in summary_sentences)

        return summary if summary.strip() else text  # fallback: return original

    except Exception as e:
        return f"[Summarization Error] {str(e)}"


# ─────────────────────────────────────────────────────────────
#  Utility: Upload .wav/.mp3 → numpy array + sample_rate
# ─────────────────────────────────────────────────────────────
def load_audio_file(uploaded_file) -> tuple[np.ndarray, int]:
    """
    Reads a Streamlit UploadedFile (.wav or .mp3).
    Returns (float64 numpy array normalised to [-1,1], sample_rate).
    """
    from scipy.io.wavfile import read as wav_read

    suffix = ".wav"
    if hasattr(uploaded_file, "name") and uploaded_file.name.endswith(".mp3"):
        suffix = ".mp3"

    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(uploaded_file.read())
        tmp_path = tmp.name

    try:
        if suffix == ".mp3":
            # Convert mp3 → wav using pydub
            audio_seg = AudioSegment.from_mp3(tmp_path)
            audio_seg = audio_seg.set_channels(1).set_frame_rate(16000)
            wav_path  = tmp_path.replace(".mp3", ".wav")
            audio_seg.export(wav_path, format="wav")
            os.unlink(tmp_path)
            tmp_path = wav_path

        sample_rate, data = wav_read(tmp_path)

        # Stereo → Mono
        if data.ndim == 2:
            data = data.mean(axis=1)

        # Normalise to float64 [-1, 1]
        data = data.astype(np.float64)
        max_val = np.max(np.abs(data))
        if max_val > 0:
            data = data / max_val

        return data, sample_rate

    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
