# 📡 Complex Random Process Analysis for Communication Systems
### with Applications to Speech Enhancement

**Team:** Navin Kumar PG (24BEC1055) · A.P. Anirudh (24BEC1158) · Kailash N H (24BEC1546)  
**Guide:** Dr. Kalaivan K | **Institute:** VIT

---

## 📁 Project File Structure

```
project/
├── app.py                    ← Main Streamlit app (5-page UI)
├── speech_engine.py          ← ASR + NLP summarization module
├── requirements.txt          ← Python dependencies
├── .streamlit/
│   └── config.toml           ← VIT Navy-Blue & Gold theme config
└── .devcontainer/
    └── devcontainer.json     ← GitHub Codespaces auto-setup
```

---

## 🚀 STEP-BY-STEP SETUP IN GITHUB CODESPACES

### ✅ STEP 1 — Create a GitHub Repository

1. Go to [github.com](https://github.com) and sign in.
2. Click the **`+`** icon (top-right) → **New repository**.
3. Name it: `random-process-analysis`
4. Set to **Public** (or Private — both work).
5. Check **"Add a README file"** → Click **Create repository**.

---

### ✅ STEP 2 — Upload All Project Files

1. On your repository page, click **`Add file`** → **`Upload files`**.
2. Upload ALL these files maintaining the folder structure:
   - `app.py`
   - `speech_engine.py`
   - `requirements.txt`
   - `.streamlit/config.toml`  ← create `.streamlit` folder first
   - `.devcontainer/devcontainer.json`  ← create `.devcontainer` folder first

   **To create folders during upload:**
   - Click **`Create new file`**
   - Type `.streamlit/config.toml` (the `/` auto-creates the folder)
   - Paste the file contents → Commit.

3. Commit each file with message: `Add project files`.

---

### ✅ STEP 3 — Launch GitHub Codespace

1. On your repository page, click the green **`<> Code`** button.
2. Click the **`Codespaces`** tab.
3. Click **`Create codespace on main`**.
4. ⏳ Wait ~3–5 minutes. GitHub will:
   - Spin up a cloud Ubuntu container
   - Read `.devcontainer/devcontainer.json`
   - Auto-install Python 3.11, ffmpeg, and all pip packages
   - Download NLTK data

---

### ✅ STEP 4 — Run the Streamlit App

Once the Codespace loads (you'll see a full VSCode in your browser):

1. Open the **Terminal** (press `` Ctrl + ` `` or go to `Terminal → New Terminal`).
2. Run this command:

```bash
streamlit run app.py
```

3. A popup will appear: **"Your application running on port 8501 is available"**
4. Click **`Open in Browser`** → Your app opens in a new tab! 🎉

---

### ✅ STEP 5 — Using the Application

| Page | What to do |
|------|-----------|
| **Page 1** Welcome | Read overview, click "Continue to Documentation" |
| **Page 2** Docs | Read the math theory, then click "Proceed to Upload" |
| **Page 3** Upload | Upload a `.wav` or `.mp3` speech file, set noise level, click "Start Processing" |
| **Page 4** Processing | Watch the pipeline — AWGN → Filter → ASR → Summary |
| **Page 5** Results | View SNR/MSE metrics, waveform graphs, transcriptions, AI summary. Download report! |

---

## ⚠️ TROUBLESHOOTING

### Problem: `ModuleNotFoundError`
```bash
pip install -r requirements.txt
```

### Problem: `ffmpeg not found`
```bash
sudo apt-get install -y ffmpeg
```

### Problem: NLTK data missing
```bash
python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab'); nltk.download('stopwords')"
```

### Problem: Port 8501 not opening
- In Codespace, go to **`Ports`** tab (bottom panel)
- Find port `8501`
- Right-click → **`Open in Browser`**

### Problem: ASR returns network error
- Codespaces requires internet for Google Speech API
- Check if your Codespace has network access (it should by default)
- Try a short audio file (< 30 seconds) for faster processing

---

## 🧮 Mathematical Theory Summary

| Symbol | Meaning |
|--------|---------|
| `s(t)` | Modulated transmit signal |
| `n(t)` | AWGN — `n(t) ~ N(0, σ²)` |
| `x(t) = s(t) + n(t)` | Received noisy signal |
| `y(t)` | Filtered output (Butterworth LPF) |
| `SNR(dB) = 10·log₁₀(Ps/Pn)` | Signal-to-Noise Ratio |
| `MSE = (1/N)·Σ[x-y]²` | Mean Square Error |

---

## 📦 Dependencies

| Library | Purpose |
|---------|---------|
| `streamlit` | 5-page interactive web UI |
| `numpy / scipy` | DSP, AWGN, Butterworth filter, FFT |
| `pydub + ffmpeg` | MP3/WAV audio conversion |
| `SpeechRecognition` | Google Web Speech ASR |
| `sumy + nltk` | LSA extractive NLP summarization |
| `plotly` | Interactive waveform & spectrum graphs |

---

## 🎯 Target SDGs

- 🏥 **SDG 3** — Good Health & Well-being (clear speech for healthcare comms)
- 📚 **SDG 4** — Quality Education (accessible audio learning)
- 🏭 **SDG 9** — Industry, Innovation & Infrastructure
- ⚖️ **SDG 10** — Reduced Inequalities (speech accessibility)
