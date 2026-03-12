# Tentative outline of our project

<details open>
<summary><strong>Overview</strong></summary>

### Welcome to the documentation wiki for our CMPE 492 senior project.

The **Football Match Highlight Detection System** is a project designed to automatically generate highlight videos from full-length football match recordings.

A typical football match lasts around **90 minutes**, but many viewers prefer watching only the **most important moments**. This system processes a full match video, detects key events, and produces a **short highlight video** summarizing the game.

The goal is to **automate the highlight creation process**, making it faster and more efficient while preserving the excitement and narrative of the match.

</details>

<details>
<summary><strong>Project Objectives</strong></summary>

The main objectives of this project are:

- Analyze full football match videos
- Detect events that are likely to be highlights
- Extract relevant video segments around those events
- Combine the segments into a concise highlight video
- Maintain the **chronological flow** of the match

</details>

---

<details>
<summary><strong>What Counts as a Highlight</strong></summary>

In football broadcasts, highlights usually include moments that significantly affect the match or generate strong reactions from players, commentators, or fans.

Typical highlight events include:

- **Goals**
- **Shots on target**
- **Major scoring chances**
- **Goalkeeper saves**
- **Yellow cards**
- **Red cards**
- **Penalty kicks**
- **Important referee decisions**
- **Player celebrations**
- **Crowd reactions**

These moments collectively form the **story of the match**.

</details>

---

<details>
<summary><strong>High-Level System Workflow</strong></summary>

### 1. Input Video
The system receives a **full football match video** as input.

### 2. Match Analysis
The video is analyzed to identify segments that may correspond to important events.

### 3. Event Detection
Potential highlight moments are detected based on patterns observed in the match.

### 4. Segment Extraction
Short clips are extracted around detected events to capture the full context of each moment.

### 5. Highlight Compilation
The extracted clips are combined into a single highlight video.

### 6. Output Video
The final result is a **condensed highlight video** summarizing the match.

</details>

---

<details>
<summary><strong>Expected Output</strong></summary>

The final highlight video should:

- Include the **most important moments of the match**
- Maintain the **chronological order** of events
- Provide a **clear summary of the game**

The generated highlights are expected to be **significantly shorter than the full match**, while still capturing the key events.

</details>

---

<details>
<summary><strong>Future Wiki Sections</strong></summary>

This wiki will be expanded with more detailed documentation about the project, including:

- Project architecture
- Event detection methods
- Dataset and video sources
- Evaluation metrics
- Implementation details
- Experimental results
- Limitations and future improvements

</details>
