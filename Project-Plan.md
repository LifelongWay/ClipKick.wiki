<div align="center">
 <h1>Project Plan</h1> 
</div>
<blockquote>
<p><strong>Objective:</strong> Building an automated pipeline that takes a raw football match video as input and outputs a highlights reel by detecting key moments using video, audio, and NLP signals.</p>
</blockquote>
<hr>
<h2>Phase 1 — Data &amp; Environment Setup</h2>
<p><strong>Goal:</strong> Prepare infrastructure, data, and tooling before any model work begins.</p>
<ul>
<li>Set up Python environment with core dependencies: <code>torch</code>, <code>opencv-python</code>, <code>ultralytics</code>, <code>librosa</code>, <code>ffmpeg-python</code>, <code>transformers</code></li>
<li>Collect and label training data (match videos with annotated highlight timestamps)</li>
<li>Define event taxonomy: <code>goal</code>, <code>near-miss</code>, <code>tackle</code>, <code>red-card</code>, <code>penalty</code>, <code>celebration</code>, <code>midfield</code></li>
<li>Set up dataset versioning and storage (S3 / local)</li>
<li>Establish baseline evaluation metric: F1-score on highlight detection per second</li>
</ul>
<p><strong>Deliverable:</strong> Labelled dataset, environment ready, evaluation harness in place.</p>
<hr>
<h2>Phase 2 — Video Layer</h2>
<p><strong>Goal:</strong> Extract meaningful visual features from raw match footage.</p>
<h3>Track A — Scene Classification</h3>
<p><strong>Step 1: Frame Sampling</strong></p>
<ul>
<li>Decode <code>.mp4</code> / <code>.ts</code> using FFmpeg / OpenCV</li>
<li>Sample at 1–5 fps → numpy arrays <code>[H, W, 3]</code></li>
</ul>
<p><strong>Step 2: CNN Feature Extraction</strong></p>
<ul>
<li>Pass each frame through a pretrained CNN backbone (InceptionV3 / ResNet50 / EfficientDet)</li>
<li>Remove the final classification layer → retain <code>1024-dim</code> embedding per frame</li>
</ul>
<p><strong>Step 3: Temporal Modeling</strong></p>
<ul>
<li>Feed frame embedding sequences into LSTM / BiLSTM / Transformer</li>
<li>Output: scene-level classification per time window</li>
</ul>
<pre><code>[frame_1_feat, frame_2_feat, ... frame_N_feat]
    ↓
LSTM / BiLSTM / Transformer
    ↓
scene class → goal / tackle / midfield / celebration
</code></pre>
<h3>Track B — Object Detection &amp; Tracking (parallel)</h3>
<p><strong>Step 4: Object Detection + Tracking</strong></p>
<ul>
<li>Run YOLOv5 / YOLOv8 per frame → bounding boxes for ball, player, referee, goalpost</li>
<li>Apply DeepSORT / ByteTrack → assign persistent IDs across frames</li>
<li>Extract trajectory data: player positions, ball velocity, formation shape</li>
</ul>
<pre><code>Frame → YOLO → bounding boxes
    ↓
DeepSORT / ByteTrack → persistent IDs
    ↓
trajectory data + optical flow
</code></pre>
<p><strong>Output:</strong> Video excitement score <code>(0–1)</code> per second of footage.</p>
<hr>
<h2>Phase 3 — Audio Layer</h2>
<p><strong>Goal:</strong> Detect crowd and commentary signals that correlate with match excitement.</p>
<p><strong>Step 1: Audio Extraction</strong></p>
<pre><code>Raw video → FFmpeg → mono WAV, 22050 Hz
</code></pre>
<p><strong>Step 2: Signal Transformation</strong></p>
<ul>
<li>Apply Short-Time Fourier Transform (STFT)</li>
<li>Convert to Mel-Spectrogram → 2D image <code>[frequency bands × time windows]</code></li>
<li>Alternative for lighter systems: MFCC (13–40 coefficients per frame)</li>
</ul>
<pre><code>Raw waveform → STFT → Mel-Spectrogram (2D image)
</code></pre>
<p><strong>Step 3: Audio CNN</strong></p>
<ul>
<li>Feed spectrogram image into 2D CNN (ResNet / EfficientNet)</li>
<li>Output: audio feature vector</li>
</ul>
<p><strong>Step 4: Event Classification</strong></p>
Signal | Meaning
-- | --
Sudden crowd volume spike | Goal / near-miss
Referee whistle (narrow frequency) | Foul / kickoff / end of half
Commentator pitch spike | Exciting moment
Sustained crowd roar | Celebration
Silence → sudden explosion | Shock goal
</body></html>