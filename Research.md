<html><head></head><body><h1>🔬 Architecture Research</h1>
<blockquote>
<p>Research page for evaluating tools and architectures across each layer of the football highlights pipeline.<br>
Each section covers alternatives, trade-offs, and a recommended pick per use case.</p>
</blockquote>
<hr>
<h2>📋 Table of Contents</h2>
<ul>
<li><a href="#-video-processing-architectures">Video Processing Architectures</a>
<ul>
<li><a href="#frame-sampling-strategies">Frame Sampling Strategies</a></li>
<li><a href="#cnn-backbones">CNN Backbones</a></li>
<li><a href="#temporal-modeling">Temporal Modeling</a></li>
<li><a href="#object-detection--tracking">Object Detection &amp; Tracking</a></li>
</ul>
</li>
<li><a href="#-audio-processing-tools">Audio Processing Tools</a>
<ul>
<li><a href="#audio-extraction">Audio Extraction</a></li>
<li><a href="#feature-extraction">Feature Extraction</a></li>
<li><a href="#audio-classification-models">Audio Classification Models</a></li>
</ul>
</li>
<li><a href="#-nlp--text-models">NLP / Text Models</a>
<ul>
<li><a href="#commentary-transcription">Commentary Transcription</a></li>
<li><a href="#event-classification-via-nlp">Event Classification via NLP</a></li>
<li><a href="#sentiment--excitement-detection">Sentiment &amp; Excitement Detection</a></li>
</ul>
</li>
<li><a href="#-mlops--pipeline-tools">MLOps &amp; Pipeline Tools</a>
<ul>
<li><a href="#experiment-tracking">Experiment Tracking</a></li>
<li><a href="#data-versioning">Data Versioning</a></li>
<li><a href="#pipeline-orchestration">Pipeline Orchestration</a></li>
<li><a href="#model-serving">Model Serving</a></li>
</ul>
</li>
<li><a href="#-decision-summary">Decision Summary</a></li>
</ul>
<hr>


## 🎬 Video Processing Architectures

<details>
<summary><strong>Frame Sampling Strategies</strong></summary>

**Goal:** Extract frames from raw video at a rate that captures key moments without overloading compute.

| Strategy | Rate | Pros | Cons |
|---|---|---|---|
| Uniform sampling | 1–5 fps | Simple, predictable | Misses fast events between frames |
| Scene-change detection | Adaptive | Only captures meaningful transitions | Complex to tune; may skip duplicate-scene events |
| Optical flow-guided | Adaptive | Motion-aware; catches fast action | High compute overhead |
| Keyframe extraction (I-frames) | Codec-native | No decode overhead | Irregular timing; codec-dependent |

**Recommended:** Start with **uniform 2–3 fps** for simplicity. Layer in **scene-change detection** (OpenCV `absdiff` or PySceneDetect) once baseline is working.

<details>
<summary><sub>📎 Notes</sub></summary>

```
- PySceneDetect: pip install scenedetect
- OpenCV absdiff threshold ~25 works well for match footage
- I-frame extraction: ffmpeg -vf "select=eq(pict_type\,I)" -vsync vfr
```

</details>
</details>

---

<details>
<summary><strong>CNN Backbones</strong></summary>

**Goal:** Produce a dense feature embedding per frame for downstream temporal modeling.

| Model | Embedding Dim | Params | ImageNet Top-1 | Notes |
|---|---|---|---|---|
| ResNet-50 | 2048 | 25M | 76.1% | Battle-tested; easy to fine-tune |
| InceptionV3 | 2048 | 24M | 78.8% | Good multi-scale features |
| EfficientNet-B4 | 1792 | 19M | 82.9% | Best accuracy/size trade-off |
| EfficientNet-B0 | 1280 | 5.3M | 77.1% | Fastest; good for edge/limited GPU |
| ConvNeXt-Small | 768 | 50M | 83.1% | Modern; strong transfer learning |
| ViT-B/16 | 768 | 86M | 81.8% | Attention-based; needs more data |

**Pros / Cons**

- **ResNet-50** — most tutorials, easiest fine-tuning, reliable baseline
- **EfficientNet-B4** — best balance of speed and accuracy for sports footage
- **ViT-B/16** — strongest with large datasets; underperforms with small training sets

**Recommended:** **EfficientNet-B4** for primary backbone. Fall back to **ResNet-50** if fine-tuning dataset is small (<10k labeled frames).

<details>
<summary><sub>📎 Notes</sub></summary>

```python
# EfficientNet-B4 feature extraction (timm)
import timm
model = timm.create_model('efficientnet_b4', pretrained=True, num_classes=0)
# num_classes=0 removes the classification head → returns embeddings
```

</details>
</details>

---

<details>
<summary><strong>Temporal Modeling</strong></summary>

**Goal:** Model sequences of frame embeddings to classify scene-level events over time.

| Architecture | Input | Output | Strengths | Weaknesses |
|---|---|---|---|---|
| LSTM | Sequential embeddings | Per-timestep class | Simple; handles variable-length sequences | Slow to train; vanishing gradient on long sequences |
| BiLSTM | Sequential embeddings | Per-timestep class | Sees future context; better accuracy | 2× LSTM compute cost |
| Temporal CNN (TCN) | Fixed-window embeddings | Window-level class | Fast; parallelizable | Fixed receptive field |
| Transformer (self-attention) | Sequential embeddings | Per-token class | Best long-range dependency | Needs more data; higher memory |
| SlowFast | Raw frames | Clip-level class | State-of-art for action recognition | Very high compute; harder to fine-tune |

**Recommended:** **BiLSTM** as the starting point — proven on sports highlight detection tasks, reasonable compute. Upgrade to **Transformer** once dataset exceeds ~50k labeled windows.

<details>
<summary><sub>📎 Notes</sub></summary>

```python
# BiLSTM setup (PyTorch)
self.lstm = nn.LSTM(input_size=1792, hidden_size=512,
                    num_layers=2, batch_first=True,
                    bidirectional=True, dropout=0.3)
```

</details>
</details>

---

<details>
<summary><strong>Object Detection & Tracking</strong></summary>

**Goal:** Detect and track ball, players, referees, and goalposts across frames.

#### Detection

| Model | mAP (COCO) | Speed (V100) | Notes |
|---|---|---|---|
| YOLOv5m | 45.4 | 8.2ms | Stable; large community; easy fine-tuning |
| YOLOv8m | 50.2 | 8.9ms | Newer; better small-object detection |
| YOLOv9c | 53.0 | 10.2ms | Latest; best accuracy; less mature ecosystem |
| RT-DETR-L | 53.0 | 9.3ms | Transformer-based; no NMS needed |
| Faster R-CNN | 42.0 | ~100ms | Two-stage; highest precision; too slow for video |

**Recommended:** **YOLOv8m** — best balance of accuracy, speed, and mature tooling for sports detection tasks.

#### Tracking

| Tracker | Algorithm | Re-ID | Occlusion Handling | Notes |
|---|---|---|---|---|
| DeepSORT | Kalman + appearance | ✅ | Medium | Classic; widely used |
| ByteTrack | Byte association | ❌ | Good | Faster than DeepSORT; no appearance model needed |
| BoT-SORT | Kalman + Re-ID + camera compensation | ✅ | Best | Best accuracy; more complex setup |
| StrongSORT | DeepSORT++ | ✅ | Good | Stronger Re-ID; slower |

**Recommended:** **ByteTrack** for speed-first deployments. **BoT-SORT** if occlusion (players clustering) is a major problem.

<details>
<summary><sub>📎 Notes</sub></summary>

```bash
# YOLOv8 + ByteTrack
pip install ultralytics
# tracking built-in:
yolo track model=yolov8m.pt source=match.mp4 tracker=bytetrack.yaml
```

</details>
</details>

---

## 🎙️ Audio Processing Tools

<details>
<summary><strong>Audio Extraction</strong></summary>

| Tool | Format Support | Speed | Notes |
|---|---|---|---|
| FFmpeg | All major formats | ⚡ Very fast | Industry standard; CLI and Python wrapper |
| librosa.load() | WAV, MP3, FLAC | Medium | Python-native; auto-resampling |
| soundfile | WAV, FLAC, OGG | Fast | Lower-level; no MP4 support directly |
| moviepy | MP4, MKV, AVI | Slow | Video-focused; audio extraction as side feature |

**Recommended:** **FFmpeg** for extraction pipeline (reliable, fast, handles any container). Use **librosa** for feature computation downstream.

```bash
# Extract mono 22050Hz WAV
ffmpeg -i match.mp4 -ac 1 -ar 22050 -vn audio.wav
```

</details>

---

<details>
<summary><strong>Feature Extraction</strong></summary>

| Feature | Dimensionality | Use Case | Notes |
|---|---|---|---|
| Mel-Spectrogram | [128 × T] | CNN input (image-like) | Best for crowd noise classification |
| MFCC | [13–40 × T] | Lightweight models, RNNs | Compact; loses some spectral detail |
| Chroma | [12 × T] | Pitch/harmony | Less useful for crowd/commentary |
| Raw waveform | [1 × T] | End-to-end models (Wav2Vec) | No manual features needed |
| CQT | [84 × T] | Music; whistle detection | Useful for referee whistle (narrow band) |

**Recommended:** **Mel-Spectrogram** (128 bands) as primary feature for CNN-based audio classifier. Add **MFCC** as auxiliary feature for LSTM branch.

<details>
<summary><sub>📎 Notes</sub></summary>

```python
import librosa
y, sr = librosa.load('audio.wav', sr=22050)
mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128, fmax=8000)
mel_db = librosa.power_to_db(mel, ref=np.max)  # shape: [128, T]
```

</details>
</details>

---

<details>
<summary><strong>Audio Classification Models</strong></summary>

| Model | Architecture | Pre-trained On | Notes |
|---|---|---|---|
| PANNs (CNN14) | CNN | AudioSet (2M clips) | Strong general audio; great starting point |
| YAMNet | MobileNet | AudioSet | Lightweight; 521 classes; TF-based |
| AST | Transformer | AudioSet + ImageNet | Best accuracy; higher compute |
| Wav2Vec 2.0 | Transformer | LibriSpeech | Speech-focused; good for commentary |
| BEATs | Transformer | AudioSet | State-of-art audio understanding (2023) |
| Custom 2D CNN | ResNet on mel | — | Train from scratch on match audio |

**Recommended:** **PANNs CNN14** for crowd noise / event detection (pre-trained on AudioSet, strong transfer). **Wav2Vec 2.0** for commentary-specific features.

<details>
<summary><sub>📎 Notes</sub></summary>

```python
# PANNs inference
import torch
model = torch.hub.load('qiuqiangkong/panns_inference', 'Cnn14',
                       sample_rate=32000, window_size=1024,
                       hop_size=320, mel_bins=64, fmin=50, fmax=14000,
                       classes_num=527)
```

</details>
</details>

---

## 📝 NLP / Text Models

<details>
<summary><strong>Commentary Transcription</strong></summary>

**Goal:** Convert spoken commentary audio to text for downstream NLP analysis.

| Tool | WER (en) | Speed | Self-hosted | Notes |
|---|---|---|---|---|
| Whisper large-v3 | ~2.7% | Medium | ✅ | Best accuracy; OpenAI; MIT license |
| Whisper medium | ~4.2% | Fast | ✅ | Good balance for real-time-ish |
| Whisper tiny | ~9.8% | ⚡ Very fast | ✅ | Edge/CPU use only |
| WhisperX | ~2.7% | Faster than Whisper | ✅ | Adds word-level timestamps via forced alignment |
| AssemblyAI | ~3.5% | Fast (API) | ❌ | Hosted; $0.65/hr audio; easy integration |
| Deepgram Nova-2 | ~3.1% | ⚡ Real-time | ❌ | Best hosted option for latency |

**Recommended:** **WhisperX** (self-hosted) — matches Whisper large accuracy + word-level timestamps essential for event time-alignment. Use **Deepgram Nova-2** if low-latency hosted API is preferred.

<details>
<summary><sub>📎 Notes</sub></summary>

```bash
pip install whisperx
whisperx audio.wav --model large-v3 --align_model WAV2VEC2_ASR_LARGE_LV60K_960H \
  --language en --output_format json
```

</details>
</details>

---

<details>
<summary><strong>Event Classification via NLP</strong></summary>

**Goal:** Given transcribed commentary segments, classify the event type (goal, foul, offside, etc.).

| Model | Params | Fine-tune Feasibility | Notes |
|---|---|---|---|
| BERT-base | 110M | ✅ Easy | Strong baseline for text classification |
| RoBERTa-base | 125M | ✅ Easy | More robust than BERT; better for short segments |
| DistilBERT | 66M | ✅ Easy | 40% smaller; 60% faster; ~97% of BERT accuracy |
| DeBERTa-v3-base | 86M | ✅ Moderate | State-of-art for classification tasks |
| GPT-4o (zero-shot) | — | ❌ No fine-tune | Strong zero-shot; expensive per token; not batch-friendly |
| Llama 3 8B | 8B | ✅ LoRA | Strong zero/few-shot; high VRAM for fine-tune |

**Recommended:** **RoBERTa-base** fine-tuned on labeled commentary segments as primary classifier. Use **GPT-4o** for generating synthetic training data (few-shot label generation).

<details>
<summary><sub>📎 Notes</sub></summary>

```python
from transformers import pipeline
classifier = pipeline('text-classification',
                      model='roberta-base',
                      tokenizer='roberta-base')
# Fine-tune on: ["GOAL scored!", "Offside flag raised", ...] → labels
```

</details>
</details>

---

<details>
<summary><strong>Sentiment & Excitement Detection</strong></summary>

**Goal:** Score commentary excitement level (0–1) to weight highlight detection.

| Approach | Granularity | Notes |
|---|---|---|
| Valence/arousal regression (RoBERTa fine-tuned) | Word-level | Most accurate; needs labeled data |
| VADER sentiment (rule-based) | Sentence-level | Zero-shot; works out of the box; football-specific terms may score poorly |
| TextBlob | Sentence-level | Simple polarity; low accuracy on sports text |
| Zero-shot via GPT-4o | Flexible | High quality but expensive |
| Keyword heuristic | Token-level | Fast; "GOAL!", "incredible", "unbelievable" → high score |

**Recommended:** **Keyword heuristic** as a fast baseline (build a football-specific excitement lexicon). Layer in **fine-tuned RoBERTa** once sentiment labels are available.

</details>

---

## ⚙️ MLOps & Pipeline Tools

<details>
<summary><strong>Experiment Tracking</strong></summary>

| Tool | Self-hosted | UI | Auto-logging | Notes |
|---|---|---|---|---|
| MLflow | ✅ | ✅ | ✅ | Most mature; works with any framework |
| Weights & Biases | ❌ (cloud) | ✅ Rich | ✅ | Best UI/collaboration; free tier available |
| Neptune.ai | ❌ (cloud) | ✅ | ✅ | Strong metadata tracking |
| ClearML | ✅ | ✅ | ✅ | Full MLOps suite; self-hostable |
| TensorBoard | ✅ | Basic | Partial | Built into TF/PyTorch; no metadata tracking |

**Recommended:** **Weights & Biases** for a research-phase project (best visibility into runs, free tier sufficient). Switch to **MLflow** if self-hosting becomes a requirement.

</details>

---

<details>
<summary><strong>Data Versioning</strong></summary>

| Tool | Storage Backend | DVC-compatible | Notes |
|---|---|---|---|
| DVC | S3, GCS, local, Azure | ✅ Native | Industry standard; Git-integrated |
| LakeFS | S3, GCS | ✅ | Git-like branching for data lakes |
| Pachyderm | Kubernetes | ❌ | Full pipeline + versioning; heavy setup |
| Hugging Face Datasets | HF Hub | ❌ | Easy for NLP datasets; less suited for video |
| Plain S3 + manifest | S3 | ❌ | Simplest; no lineage tracking |

**Recommended:** **DVC + S3** — minimal overhead, Git-integrated, industry standard. Use **LakeFS** if data branches (train/val splits, augmented versions) become complex.

</details>

---

<details>
<summary><strong>Pipeline Orchestration</strong></summary>

| Tool | Type | Complexity | Notes |
|---|---|---|---|
| Apache Airflow | DAG scheduler | High | Powerful; heavy setup; good for production |
| Prefect | Python-native flows | Medium | Modern; easier than Airflow; good UI |
| Dagster | Asset-based | Medium | Best for data-asset lineage; growing ecosystem |
| ZenML | ML-specific | Low | Designed for ML pipelines; portable steps |
| Simple Python scripts | Sequential | Very low | Fine for research phase; no DAG management |

**Recommended:** **ZenML** during research/prototyping (ML-first design, low overhead). Migrate to **Prefect** or **Dagster** for production scheduling.

</details>

---

<details>
<summary><strong>Model Serving</strong></summary>

| Tool | Latency | Scalability | GPU Support | Notes |
|---|---|---|---|---|
| FastAPI + Uvicorn | Low | Manual scaling | ✅ | Full control; simple REST API |
| TorchServe | Low | Good | ✅ | PyTorch-native; model versioning built-in |
| Triton Inference Server | Very low | Excellent | ✅ | NVIDIA; best for multi-model serving |
| BentoML | Low | Good | ✅ | Easy packaging; Docker-friendly |
| Ray Serve | Low | Excellent | ✅ | Distributed; good for ensemble models |

**Recommended:** **FastAPI** for early-stage demo/research serving. **Triton** if the pipeline needs to serve video + audio + NLP models concurrently at production load.

</details>

---

## ✅ Decision Summary

| Layer | Recommended Pick | Runner-up |
|---|---|---|
| Frame sampling | Uniform 2–3 fps + PySceneDetect | I-frame extraction |
| CNN backbone | EfficientNet-B4 | ResNet-50 |
| Temporal model | BiLSTM | Transformer |
| Object detection | YOLOv8m | YOLOv5m |
| Object tracking | ByteTrack | BoT-SORT |
| Audio extraction | FFmpeg | librosa |
| Audio features | Mel-Spectrogram (128) | MFCC |
| Audio classifier | PANNs CNN14 | AST |
| Transcription | WhisperX large-v3 | Deepgram Nova-2 |
| NLP classifier | RoBERTa-base (fine-tuned) | DeBERTa-v3-base |
| Excitement scoring | Keyword heuristic → RoBERTa | VADER |
| Experiment tracking | Weights & Biases | MLflow |
| Data versioning | DVC + S3 | LakeFS |
| Orchestration | ZenML | Prefect |
| Model serving | FastAPI | Triton |

---

<sub>Last updated: 2026-03-13 · Research phase — decisions subject to change based on benchmark results</sub>