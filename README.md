 <div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:312E81,40:7C3AED,75:DB2777,100:06B6D4&height=210&section=header&text=Speech%20AI%20Lab&fontSize=48&fontColor=ffffff&animation=fadeIn&fontAlignY=38" width="100%" />

<img src="assets/anime-intro.gif" width="85%" alt="Anime character introducing the speech AI project" />

<br/>

<img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=600&size=19&duration=2800&pause=900&color=C084FC&center=true&vCenter=true&width=650&lines=Hello%2C+Welcome+to+my+AI+Project!;Listening+to+Speech+with+Transformers;Understanding+Predictions+with+Explainable+AI" alt="Animated typing introduction" />

<br/>

<img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" />
<img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" />
<img src="https://img.shields.io/badge/HTML-E34F26?style=for-the-badge&logo=html5&logoColor=white" />
<img src="https://img.shields.io/badge/CSS-1572B6?style=for-the-badge&logo=css3&logoColor=white" />
<img src="https://img.shields.io/badge/JavaScript-F7DF1E?style=for-the-badge&logo=javascript&logoColor=black" />
<img src="https://img.shields.io/badge/Explainable_AI-9B59B6?style=for-the-badge" />

### 🌸 Explainable Transformer-Based Dysarthric Speech Classification

*From human speech to intelligent predictions — with explanations.*

🎧 Audio Intelligence · 🧠 Transformers · 🔍 Explainable AI · 🌐 Web Application

</div>

---

# 🌷 01. Welcome to the Project

Imagine a computer that can analyze speech patterns, classify audio recordings, and show which parts of the input influenced its prediction.

That's what this project explores!

**Explainable Transformer-Based Dysarthric Speech Classification** is an academic deep learning project that investigates the classification of dysarthric and typical speech using the **TORGO Speech Database**.

The project combines audio processing, Log-Mel spectrograms, an Audio Spectrogram Transformer (AST), and Explainable AI.

It also includes an HTML-based web interface for interacting with the application.

# 🎯 02. Project Objectives

| Objective | Description |
|---|---|
| 🎧 Audio Processing | Prepare speech recordings for analysis |
| 🌈 Spectrogram Generation | Convert audio into Log-Mel representations |
| 🧠 Transformer Learning | Apply an Audio Spectrogram Transformer |
| 🎯 Speech Classification | Classify dysarthric and typical speech |
| 🔍 Explainable AI | Investigate predictions using Integrated Gradients |
| 🌐 Web Interface | Provide an HTML-based user interface |

# 🗺️ 03. The AI Pipeline

<div align="center">

### How the system works

</div>

```mermaid
flowchart TD
    A(["🎧 TORGO Audio Dataset"]) --> B["🎵 Audio Preprocessing"]
    B --> C["🌈 Log-Mel Spectrogram"]
    C --> D["🧩 2D Patch Creation"]
    D --> E["🔢 Patch Embeddings"]
    E --> F["🧠 AST Transformer"]
    F --> G["✨ Self-Attention"]
    G --> H{"🎯 Binary Classification"}
    H --> I(["🩷 Dysarthric Speech"])
    H --> J(["💙 Typical Speech"])
    I --> K["🔍 Integrated Gradients"]
    J --> K
    K --> L(["🌟 Attribution Heatmap"])

    classDef pink fill:#FCE7F3,stroke:#DB2777,color:#831843
    classDef purple fill:#EDE9FE,stroke:#7C3AED,color:#4C1D95
    classDef cyan fill:#CFFAFE,stroke:#0891B2,color:#164E63
    classDef blue fill:#DBEAFE,stroke:#2563EB,color:#1E3A8A

    class A,I pink
    class B,F,G,K purple
    class C,L cyan
    class D,E,J,H blue
```

# 🎧 04. Audio Processing

Before a Transformer can analyze speech, the raw audio must be converted into a suitable numerical representation.

### 🌈 Log-Mel Spectrogram

A Log-Mel spectrogram represents how the energy of different frequency bands changes over time.

- **X-axis:** Time
- **Y-axis:** Mel frequency
- **Color intensity:** Log-scaled energy

This representation allows the model to process audio as a two-dimensional input.

# 🧠 05. Audio Spectrogram Transformer (AST)

The Audio Spectrogram Transformer applies Transformer-based learning to audio spectrograms.

Its main processing stages are:

1. Convert the spectrogram into two-dimensional patches.
2. Transform patches into embeddings.
3. Add positional information.
4. Process embeddings through Transformer encoder layers.
5. Use learned representations for classification.

### ✨ Self-Attention

Self-attention helps the model learn relationships between different spectrogram patches.

```mermaid
flowchart LR
    A["🧩 Input Patches"] --> B["🔎 Query"]
    A --> C["🔑 Key"]
    A --> D["💎 Value"]
    B --> E["✨ Attention Scores"]
    C --> E
    E --> F["🧠 Weighted Information"]
    D --> F
    F --> G["🌟 Contextual Representation"]

    style A fill:#FCE7F3,stroke:#DB2777,color:#831843
    style E fill:#EDE9FE,stroke:#7C3AED,color:#4C1D95
    style G fill:#CFFAFE,stroke:#0891B2,color:#164E63
```

# 🎯 06. Binary Speech Classification

The project investigates two speech categories:

| Class | Meaning |
|---|---|
| 🩷 Dysarthric Speech | Speech recordings from speakers with dysarthria |
| 💙 Typical Speech | Speech recordings from typical control speakers |

The model's predictions can be evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

*Experimental results will be reported only after evaluation.*

# 🔍 07. Explainable AI — Integrated Gradients

A classification result tells us what the model predicted. Explainable AI helps investigate which input features contributed to that prediction.

This project uses **Integrated Gradients (IG)**.

Integrated Gradients compares an input with a baseline and accumulates gradients along the path between them.

### What does the visualization show?

- 🔴 Positive attribution regions for a selected class.
- 🔵 Negative attribution regions for a selected class.
- 🌈 Different attribution strengths across time-frequency regions.

<div align="center">

### Understanding the model's attention to input features

<img src="assets/integrated_gradients.png" width="85%" alt="Integrated Gradients visualization" />

*Replace this image with an actual explanation generated by the model.*

</div>

Attribution is a model-interpretation technique. It does not establish medical causation.

# 🌐 08. Web Application

The project includes an **HTML-based web application** designed to provide a user-friendly interface for interacting with the speech classification system.

### Frontend Technologies

| Technology | Purpose |
|---|---|
| HTML | Webpage structure |
| CSS | Styling and visual design |
| JavaScript | Frontend interactions |

The application connects to the AI model through the backend or inference mechanism implemented in this repository.

<div align="center">

### 🎀 Application Preview

<img src="assets/demo.gif" width="90%" alt="Web application demonstration" />

*Replace with a real recording of the working application.*

</div>

# 💻 09. Technology Stack

| Technology | Role |
|---|---|
| Python | Main programming language |
| PyTorch | Deep learning |
| Hugging Face Transformers | AST model implementation, if used |
| Librosa | Audio processing, if used |
| Captum | Integrated Gradients, if used |
| NumPy | Numerical operations |
| Scikit-learn | Evaluation metrics |
| Matplotlib | Visualization |
| HTML | Frontend structure |
| CSS | Frontend styling |
| JavaScript | Frontend functionality |

# 📁 10. Project Structure

```text
Explainable-Dysarthric-Speech-Classification/
│
├── index.html
├── style.css
├── script.js
│
├── app.py
├── requirements.txt
│
├── notebooks/
│   └── TORGO_AST_Classification.ipynb
│
├── models/
│
├── assets/
│   ├── anime-intro.gif
│   ├── demo.gif
│   ├── audio_input.png
│   ├── spectrogram.png
│   ├── prediction.png
│   └── integrated_gradients.png
│
├── .gitignore
└── README.md
```

*This is an illustrative structure. Adjust it to match the actual files in the repository.*

# 🚀 11. Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/YOUR-USERNAME/Explainable-Dysarthric-Speech-Classification.git
```

### 2. Open the project folder

```bash
cd Explainable-Dysarthric-Speech-Classification
```

### 3. Install Python dependencies

```bash
pip install -r requirements.txt
```

### 4. Launch the application

For a standalone HTML frontend, open `index.html` in your browser.

If the frontend requires a Python backend or model server, start that service using the actual command and configuration provided by the project.

# 🎧 12. Dataset

This project uses the **TORGO Speech Database**, which contains speech recordings from speakers with dysarthria and typical control speakers.

The original dataset is not included in this repository. Obtain it through its authorized distribution source and configure the local dataset path before running the experiments.

# ⚠️ 13. Limitations & Responsible AI

- The dataset has a limited number of speakers.
- Recording conditions may influence model predictions.
- Speaker-independent evaluation is important for testing generalization.
- Integrated Gradients provides model attributions, not clinical explanations.
- Performance on TORGO does not guarantee performance on other populations or real-world clinical recordings.

**This is an academic research project, not a medical diagnostic system.**

# 🔮 14. Future Work

- 🌍 Evaluate on additional speech datasets.
- 🧠 Investigate alternative Transformer architectures.
- 🎯 Improve speaker-independent generalization.
- 🔍 Compare multiple Explainable AI methods.
- 🎨 Improve spectrogram and attribution visualizations.
- 🤝 Explore assistive speech technology applications.

# 👩‍💻 15. Developer

<div align="center">

<img src="https://capsule-render.vercel.app/api?type=soft&color=0:FCE7F3,50:EDE9FE,100:CFFAFE&height=100&text=Sara%20Jahangir&fontSize=32&fontColor=6B21A8" width="90%" />

### 🌸 Sara Jahangir

**BS Artificial Intelligence**

Artificial Intelligence · Deep Learning · Robotics · Explainable AI

*Building intelligent systems, one experiment at a time.*

</div>

---

<div align="center">

### 💜 Thank You for Visiting!

*Making AI more understandable, one spectrogram at a time.*

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:312E81,40:7C3AED,75:DB2777,100:06B6D4&height=120&section=footer" width="100%" />

</div>
