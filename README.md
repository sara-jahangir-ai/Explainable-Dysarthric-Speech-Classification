 <div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:312E81,35:7C3AED,70:DB2777,100:06B6D4&height=230&section=header&text=Speech%20AI%20Lab&fontSize=48&fontColor=ffffff&animation=fadeIn&fontAlignY=38" width="100%"/>

<a href="https://readme-typing-svg.demolab.com">
<img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=500&size=18&duration=2800&pause=900&color=DB2777&center=true&vCenter=true&width=650&lines=Listening+to+Speech+with+AI+%F0%9F%8E%A7;Learning+with+Audio+Transformers+%F0%9F%A7%A0;Explaining+Predictions+with+XAI+%E2%9C%A8" alt="Animated project tagline"/>
</a>

<br/>

<img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white"/>
<img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white"/>
<img src="https://img.shields.io/badge/AST-7C3AED?style=for-the-badge"/>
<img src="https://img.shields.io/badge/Explainable_AI-DB2777?style=for-the-badge"/>
<img src="https://img.shields.io/badge/Research-06B6D4?style=for-the-badge"/>

<br/><br/>

### 🌷 Understanding Speech Through Transformers & Explainable AI

*An experimental deep learning project for dysarthric speech classification using spectrograms.*

<br/>

**🎧 Audio Intelligence · 🧠 Transformers · 🔍 Explainable AI**

</div>

---

# 🌸 01. Welcome to the Project

Imagine teaching a computer to recognize patterns in human speech — and then asking it to explain which parts of the audio influenced its decision.

That's the idea behind this project!

**Explainable Transformer-Based Dysarthric Speech Classification** explores how deep learning can distinguish between dysarthric and typical speech recordings using the TORGO Speech Database.

The system combines:

- 🎧 Audio signal processing
- 🌈 Log-Mel spectrograms
- 🧠 Audio Spectrogram Transformer (AST)
- 🎯 Binary classification
- 🔍 Integrated Gradients for Explainable AI

Our goal is to investigate not only what the model predicts, but also which input regions influence its predictions.

# 🎯 02. Project Goals

| ✨ Goal | 🔬 Description |
|---|---|
| 🎧 Audio Processing | Prepare speech recordings for model input |
| 🌈 Spectrograms | Represent audio in the time-frequency domain |
| 🧠 Transformer Learning | Apply a pretrained AST architecture |
| 🎯 Classification | Distinguish dysarthric and typical speech |
| 🔍 Explainability | Investigate predictions using Integrated Gradients |
| 📊 Evaluation | Measure performance using classification metrics |

# 🗺️ 03. The AI Journey

<div align="center">

### From Audio Waves to Explainable Predictions

</div>

```mermaid
flowchart TD
    A(["🎧 TORGO Audio Dataset"]):::pink
    B["🎵 Audio Preprocessing"]:::purple
    C["🌈 Log-Mel Spectrogram"]:::cyan
    D["🧩 2D Patch Creation"]:::lavender
    E["🔢 Patch Embeddings"]:::blue
    F["🧠 AST Transformer"]:::purple
    G["✨ Self-Attention"]:::pink
    H{"🎯 Binary Classification"}:::cyan
    I(["🩷 Dysarthric Speech"]):::pink
    J(["💙 Typical Speech"]):::blue
    K["🔍 Integrated Gradients"]:::purple
    L(["🌟 XAI Attribution Heatmap"]):::cyan

    A --> B --> C --> D --> E --> F --> G --> H
    H --> I
    H --> J
    I --> K
    J --> K
    K --> L

    classDef pink fill:#FCE7F3,stroke:#DB2777,color:#831843,stroke-width:2px
    classDef purple fill:#EDE9FE,stroke:#7C3AED,color:#4C1D95,stroke-width:2px
    classDef cyan fill:#CFFAFE,stroke:#0891B2,color:#164E63,stroke-width:2px
    classDef lavender fill:#F3E8FF,stroke:#A855F7,color:#581C87,stroke-width:2px
    classDef blue fill:#DBEAFE,stroke:#2563EB,color:#1E3A8A,stroke-width:2px
```

# 🎧 04. Meet the Audio Representation

A computer does not understand an audio recording in the same way a human listener does. We first convert the signal into a numerical representation.

### 🌈 Log-Mel Spectrogram

A spectrogram displays how frequency-related energy changes over time.

- Horizontal axis → Time
- Vertical axis → Frequency
- Color intensity → Signal energy

The Mel scale provides a perceptually motivated frequency representation, while logarithmic compression helps represent a wide range of energy values.

<div align="center">

**🎨 From sound to a visual representation**

<img src="https://upload.wikimedia.org/wikipedia/commons/thumb/4/47/Linear_and_logarithmic_spectrogram.png/800px-Linear_and_logarithmic_spectrogram.png" width="85%" alt="Example spectrogram"/>

<sub>Illustrative spectrogram reference; not a result from the TORGO experiment.</sub>

</div>

# 🧠 05. Inside the Transformer

### Audio Spectrogram Transformer (AST)

AST applies a Transformer architecture to spectrogram patches for audio classification.

Its processing stages include:

1. Divide the spectrogram into two-dimensional patches.
2. Convert patches into numerical embeddings.
3. Add positional information.
4. Process embeddings through Transformer encoder layers.
5. Use contextual information for classification.

### ✨ Why Self-Attention?

Self-attention allows different patches to exchange information.

A patch can receive information from other positions, helping the model learn relationships across the spectrogram.

```mermaid
flowchart LR
    A["🧩 Patch Input"]:::pink
    B["🔎 Query"]:::cyan
    C["🔑 Key"]:::purple
    D["💎 Value"]:::blue
    E["✨ Attention Weights"]:::pink
    F["🧠 Contextual Output"]:::lavender

    A --> B
    A --> C
    A --> D
    B --> E
    C --> E
    E --> F
    D --> F

    classDef pink fill:#FCE7F3,stroke:#DB2777,color:#831843
    classDef cyan fill:#CFFAFE,stroke:#0891B2,color:#164E63
    classDef purple fill:#EDE9FE,stroke:#7C3AED,color:#4C1D95
    classDef blue fill:#DBEAFE,stroke:#2563EB,color:#1E3A8A
    classDef lavender fill:#F3E8FF,stroke:#A855F7,color:#581C87
```

# 🎯 06. Speech Classification

The project investigates a binary classification task.

<div align="center">

| 🩷 Dysarthric Speech | 💙 Typical Speech |
|---|---|
| Recordings from speakers with dysarthria | Recordings from typical control speakers |

</div>

The model produces class scores for the two categories.

### 📊 Evaluation Metrics

We assess the model using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix
- Classification Report

Speaker-independent evaluation is important: recordings from the same speaker should not be shared across training and test sets.

**Actual experimental results will be added after the model has been evaluated.**

# 🔍 07. Explainable AI — Integrated Gradients

A prediction tells us the model's output. Explainable AI helps us investigate which input features influenced that output.

This project uses **Integrated Gradients (IG)**.

### 🌟 How does it work?

Integrated Gradients compares an actual input with a baseline and accumulates gradients along the path between them.

It produces attribution scores for input features.

### What can we visualize?

- 🔴 Regions with positive attribution for the selected class.
- 🔵 Regions with negative attribution for the selected class.
- 🌈 Time-frequency regions with different attribution strengths.

<div align="center">

### The Explanation Stage

<img src="assets/integrated_gradients.png" width="85%" alt="Integrated Gradients heatmap placeholder"/>

<sub>Replace this placeholder with an actual heatmap generated by your trained model.</sub>

</div>

*Attribution values describe the model's sensitivity to input features; they are not proof of medical causation.*

# 💻 08. Technology Wonderland

<div align="center">

| Technology | What it does |
|---|---|
| 🐍 Python | Main programming language |
| 🔥 PyTorch | Deep learning framework |
| 🤗 Hugging Face | Pretrained AST implementation |
| 🎵 Librosa | Audio processing |
| 🧩 Captum | Integrated Gradients |
| 🔢 NumPy | Numerical computation |
| 📊 Scikit-learn | Model evaluation |
| 🎨 Matplotlib | Visualization |
| 🖥️ Streamlit | Application interface, if used |

</div>

# 🖼️ 09. Application Gallery

<div align="center">

### 🎀 A Little Preview of the Project

</div>

Add your own application screenshots below.

| 🎧 Audio Input | 🌈 Spectrogram |
|---|---|
| `assets/audio_input.png` | `assets/spectrogram.png` |

| 🎯 Classification | 🔍 XAI Explanation |
|---|---|
| `assets/prediction.png` | `assets/integrated_gradients.png` |

### 🎬 Application Demo

Once you record your application, upload the GIF to `assets/demo.gif`.

<div align="center">

<img src="assets/demo.gif" width="90%" alt="Application demonstration placeholder"/>

<sub>Replace this with a real screen recording of your application.</sub>

</div>

# 📁 10. Project Structure

```text
Explainable-Dysarthric-Speech-Classification/
│
├── app.py
├── requirements.txt
├── README.md
│
├── notebooks/
│   └── TORGO_AST_Classification.ipynb
│
├── models/
│   └── model_checkpoint/
│
├── assets/
│   ├── demo.gif
│   ├── audio_input.png
│   ├── spectrogram.png
│   ├── prediction.png
│   └── integrated_gradients.png
│
└── .gitignore
```

*This is a suggested layout. Keep only files and folders that actually exist in your repository.*

# 🚀 11. Getting Started

### Step 1 — Clone the Repository

```bash
git clone https://github.com/YOUR-USERNAME/Explainable-Dysarthric-Speech-Classification.git
```

### Step 2 — Open the Project

```bash
cd Explainable-Dysarthric-Speech-Classification
```

### Step 3 — Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4 — Launch the Application

For a Streamlit application:

```bash
streamlit run app.py
```

Use the correct launch command for your actual application.

### 🎧 Dataset Setup

This project uses the TORGO Speech Database.

The original recordings are not included in this repository. Obtain the dataset through its authorized distribution source and configure the dataset path according to the project instructions.

# 🌱 12. Limitations & Responsible AI

Every AI project has limitations, and understanding them is part of good research.

- TORGO contains a limited number of speakers.
- Recording conditions may influence model predictions.
- Speaker-independent testing is essential for evaluating generalization.
- Integrated Gradients provides attribution, not a medical explanation.
- Performance on this dataset does not guarantee performance in real-world clinical settings.

**This project is an experimental academic speech classification system, not a clinical diagnostic tool.**

# 🔮 13. Future Dreams

Some possible directions for future research:

- 🌍 Testing on additional speech datasets.
- 🧠 Exploring alternative Transformer architectures.
- 🎯 Improving speaker-independent generalization.
- 🔍 Comparing multiple Explainable AI techniques.
- 🎨 Developing more informative visualization methods.
- 🤝 Investigating applications in assistive speech technology.

# 👩‍💻 14. About the Developer

<div align="center">

<img src="https://capsule-render.vercel.app/api?type=soft&color=0:FCE7F3,50:EDE9FE,100:CFFAFE&height=100&text=Sara%20Jahangir&fontSize=32&fontColor=6B21A8" width="90%"/>

### 🌸 Sara Jahangir

**BS Artificial Intelligence**

AI · Machine Learning · Deep Learning · Robotics · Explainable AI

*Building intelligent systems, one experiment at a time.*

</div>

---

<div align="center">

### 💜 Thank You for Visiting!

**Making AI more understandable, one spectrogram at a time.**

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:312E81,35:7C3AED,70:DB2777,100:06B6D4&height=130&section=footer" width="100%"/>

</div>
