<div align="center">
  <h1>Project Plan</h1>
  <img src="https://github.com/user-attachments/assets/fd0e42b3-c947-468f-b484-a052243bfce8" 
       alt="clipkick_diagr" 
       style="max-width: 100%; height: auto;" />
</div>

<details>
<summary>📎 PlantUML source</summary>

```plantuml
@startuml
title AI Football Highlights — Pipeline Diagram
' (same as your original, unchanged)
@enduml
````

</details>

---

> **Objective:**
> Build a fully automated multimodal AI pipeline that transforms raw football match footage into structured highlight clips by combining **audio**, **visual**, and **language** signals.

---

# 🚀 Project Phases

---

<details>
<summary><strong>Phase 1 — Audio Layer</strong></summary>

### 🎯 Goal

Extract excitement signals from raw audio using energy and emotion analysis.

### ⚙️ Pipeline

* **Audio Extraction**

  * FFmpeg → mono WAV (22050 Hz)

* **Track 1 — Energy Analysis**

  * Short-Time Energy (RMS)
  * Detect:

    * Crowd spikes → goals / near-miss
    * Sustained roar → celebration
    * Silence → explosion → shock events

* **Track 2 — Spectral / Emotion Analysis**

  * STFT → Mel-Spectrogram
  * Alternative: MFCC (13–40 coeffs)
  * Models:

    * wav2vec2 OR MFCC + LSTM
  * Detect:

    * Pitch increase → excitement
    * Speech rate / tremolo → intensity

* **Audio Fusion**

  ```
  Audio Score = Energy × 0.6 + Emotion × 0.4
  ```

### 📦 Output

* Audio excitement score (0–1) per second

### ✅ Deliverable

* Working audio scoring pipeline

</details>

---

<details>
<summary><strong>Phase 2 — Visual Layer (Part 1)</strong></summary>

### 🎯 Goal

Extract semantic scene understanding from video frames.

### ⚙️ Pipeline

* **Frame Sampling**

  * FFmpeg / OpenCV
  * 1–5 FPS → `[H, W, 3]`

* **CNN Feature Extraction**

  * Models:

    * InceptionV3 / ResNet50 / EfficientDet
  * Output:

    * ~1024-dim embedding per frame

* **Temporal Modeling**

  * LSTM / BiLSTM / Transformer

  ```
  [f1, f2, ... fN] → scene classification
  ```

### 📦 Output

* Scene labels:

  * goal / tackle / midfield / celebration

### ✅ Deliverable

* Scene classification model producing time-aligned labels

</details>

---

<details>
<summary><strong>Phase 3 — NLP / Commentary Layer</strong></summary>

### 🎯 Goal

Extract semantic meaning and excitement from commentary.

### ⚙️ Pipeline

* **Speech-to-Text**

  * Whisper / AWS Transcribe
  * Timestamped transcript

* **Sentiment Analysis**

  * BERT / LLM embeddings
  * Output:

    * Excitement score (0–1)

* **Narrative Context**

  * GPT / Video-LLaMA
  * Understand:

    * Game importance
    * Event buildup

### 📦 Output

* NLP excitement score (0–1) per second

### ✅ Deliverable

* Commentary-aware excitement scoring

</details>

---

<details>
<summary><strong>Phase 4 — Fusion of Implemented Layers</strong></summary>

### 🎯 Goal

Combine Audio + Visual (Part 1) + NLP into a unified signal.

### ⚙️ Fusion Strategy

* Weighted sum OR learned fusion model

```
Final Score = Video × 0.5 + Audio × 0.4 + NLP × 0.1
```

* Optional:

  * Transformer-based multimodal fusion
  * Fully connected layer

### 📦 Output

* Unified excitement score (0–1) per second

### ✅ Deliverable

* First end-to-end scoring system

---

## 🟡 MVP Milestone

✔ Multimodal scoring pipeline working
✔ Time-aligned excitement signals
✔ Ready for clip extraction logic

</details>

---

<details>
<summary><strong>Phase 5 — Video Layer (Part 2)</strong></summary>

### 🎯 Goal

Enhance visual understanding with object-level tracking.

### ⚙️ Pipeline

* **Object Detection**

  * YOLOv5 / YOLOv8
  * Detect:

    * ball, players, referee, goalpost

* **Multi-Object Tracking**

  * DeepSORT / ByteTrack
  * Assign persistent IDs

* **Trajectory Analysis**

  * Optical Flow + NumPy / Pandas
  * Extract:

    * Ball velocity
    * Player movement
    * Formation structure

### 📦 Output

* Motion-aware features
* Contextual visual signals

### ✅ Deliverable

* Tracking + trajectory-aware features integrated

</details>

---

<details>
<summary><strong>Phase 6 — Final Fusion & Output Generation</strong></summary>

### 🎯 Goal

Convert excitement signals into actual highlight clips.

### ⚙️ Pipeline

* **Final Fusion Update**

  * Integrate tracking features into scoring

* **Thresholding**

  * Detect highlight segments:

    ```
    score > threshold → event
    ```

* **Clip Detection**

  * Merge nearby timestamps
  * Apply min-duration filter

* **Clip Assembler**

  * FFmpeg / MoviePy
  * Add:

    * 2–3 sec buffer before/after event

* **Post-Processing**

  * Resize:

    * 16:9 / 9:16 / 1:1
  * Subtitles (multilingual)
  * Thumbnail generation
  * Metadata tagging

### 📦 Output

* Final highlights video (.mp4)

---

## 🟢 Full Implementation Milestone

✔ End-to-end pipeline complete
✔ Automated highlight generation
✔ Ready for deployment

</details>

---

<details>
<summary><strong>Phase 7 — Fine-Tuning</strong></summary>

### 🎯 Goal

Improve accuracy, robustness, and production readiness.

### ⚙️ Tasks

* Hyperparameter tuning (fusion weights, thresholds)
* Model fine-tuning on labeled match datasets
* Reduce false positives / missed events
* Domain adaptation (different leagues, languages)
* Performance optimization (latency, batching)

### 📊 Metrics

* F1-score (event detection)
* Precision / Recall
* Clip quality evaluation

---

## 🔵 Fine-Tuning Milestone

✔ Production-level performance
✔ Stable and optimized pipeline

</details>

---

# 🧠 Tech Stack Overview

* **Video:** OpenCV, FFmpeg, YOLO, DeepSORT
* **Audio:** Librosa, wav2vec2
* **NLP:** Whisper, BERT, LLMs
* **ML Frameworks:** PyTorch, Transformers
* **Processing:** NumPy, Pandas
* **Deployment:** TBD (Cloud / API)

---

# 📌 Notes

* Design is **modular** → each layer can be improved independently
* Pipeline supports **real-time or batch processing**
* Future extension:

  * Live highlights generation
  * Personalized highlights (team/player-based)

---
