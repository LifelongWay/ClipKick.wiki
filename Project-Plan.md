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

start

:Raw Match Video (.mp4 / .ts);

fork

  group VIDEO LAYER {

    :Frame Sampler\nFFmpeg / OpenCV\n1–5 fps → [H, W, 3] numpy arrays;

    fork
      group Track A — Scene Classification {
        :CNN Backbone\nInceptionV3 / ResNet50 / EfficientDet\nRemove final layer → 1024-dim feature vector;
        :Temporal Sequence Model\nLSTM / BiLSTM / Transformer\n[f1, f2 ... fN] → scene class\n(goal / tackle / midfield / celebration);
      }
    fork again
      group Track B — Object Detection {
        :Object Detector\nYOLOv5 / YOLOv8\nbounding boxes: ball, player, referee, goalpost;
        :Multi-Object Tracker\nDeepSORT / ByteTrack\npersistent IDs across frames;
        :Trajectory Analyser\nPandas / NumPy + Optical Flow\nplayer positions, ball velocity, formation shape;
      }
    end fork

    :Video Excitement Score (0–1) per second;
  }

fork again

group AUDIO LAYER {
  :Audio Extractor\nFFmpeg\nmono WAV, 22050 Hz;
  fork
    group Track 1 — Energy Analysis {
      :Short-Time Energy\nRMS energy per frame\nAmplitude envelope;
      :Energy Excitement Signal (0–1)\ncrowd volume spike → goal / near-miss\nsustained roar → celebration\nsilence → explosion → shock goal;
    }
  fork again
    group Track 2 — Spectral / Pitch Analysis {
      :Signal Transform\nSTFT → Mel-Spectrogram [freq x time]\nor MFCC (13–40 coeffs);
      :Speech Emotion Recognition\nwav2vec2 / MFCC + LSTM\npitch contour, speech rate, tremolo;
      :Emotion Excitement Signal (0–1)\ncommentator pitch up → excitement\nrising pitch → near-miss / goal;
    }
  end fork
  :Audio Fusion\nEnergy × 0.6 + Emotion × 0.4\n→ Audio Excitement Score (0–1) per second;
}

fork again

  group NLP / COMMENTARY LAYER {
    :Speech-to-Text\nWhisper / AWS Transcribe\ntimestamped transcript;
    :Sentiment Scorer\nBERT / LLM embedding\n→ excitement score (0–1);
    :Narrative Context\nGPT / Video-LLaMA\ngame-state reasoning;
    :NLP Excitement Score (0–1) per second;
  }

end fork

group FUSION LAYER {
  :Multimodal Fusion\nVideo x 50% + Audio x 40% + NLP x 10%\nWeighted sum or Transformer / FC layer\n→ Final Excitement Score (0–1) per second;
  :Threshold and Clip Detector\napply score cutoff\nmark [t_start, t_end] timestamps\nmerge nearby events\nmin-length filter → remove false positives;
}

group OUTPUT LAYER {
  :Clip Assembler\nFFmpeg / MoviePy\ncut + stitch + 2–3s buffer per event;
  :Post-Processing\nauto-resize: 16:9 / 9:16 / 1:1\nmultilingual subtitles\nthumbnail + metadata generation;
  :Highlights Video (.mp4)\nbroadcast / OTT / social / CMS;
}

stop
@enduml
```
</details>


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
<p><strong>Deliverable:</strong> Labeled dataset, environment ready, evaluation harness in place.</p>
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
<li>Run YOLOv5 / YOLOv8 per frame → bounding boxes for ball, players, referee, goalpost</li>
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
Signal -> Meaning <br/>
 ------ -> ------- <br/>
 Sudden crowd volume spike -> Goal / near-miss <br/>
 Referee whistle (narrow frequency) -> Foul / kickoff / end of half <br/>
 Commentator pitch spike -> Exciting moment <br/>
 Sustained crowd roar -> Celebration <br/>
 Silence → sudden explosion -> Shock goal 
</body></html>