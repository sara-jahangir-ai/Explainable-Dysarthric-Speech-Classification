 <div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:101828,50:164E63,100:0891B2&height=210&section=header&text=Explainable%20Speech%20AI&fontSize=38&fontColor=ffffff&animation=fadeIn&fontAlignY=38" width="100%"/>

<a href="https://readme-typing-svg.demolab.com">
<img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=500&size=18&duration=3000&pause=1000&color=22D3EE&center=true&vCenter=true&width=650&lines=Audio+Spectrogram+Transformer;Dysarthric+Speech+Classification;Explainable+AI+with+Integrated+Gradients" alt="Typing SVG"/>
</a>

<br/>

<img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white"/>
<img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white"/>
<img src="https://img.shields.io/badge/Transformers-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black"/>
<img src="https://img.shields.io/badge/Explainable_AI-8B5CF6?style=for-the-badge"/>

<br/><br/>

**Understanding Speech Through Transformers and Explainable AI**

</div>

---

# 01. Project Overview

Speech is one of the most important forms of human communication. However, motor speech disorders such as dysarthria can affect speech production, articulation, and intelligibility.

This project explores the use of **Transformer-based deep learning** to classify speech recordings into two categories:

- **Dysarthric Speech**
- **Typical Speech (Control)**

Using the **TORGO Speech Database**, the system processes audio recordings through log-Mel spectrogram representations and applies the **Audio Spectrogram Transformer (AST)** for classification.

To improve model transparency, **Integrated Gradients** is used as an Explainable AI technique to visualize which time-frequency regions influence the model's predictions.

The project combines audio processing, deep learning, Transformer architecture, binary classification, and explainability in one experimental system.

# 02. Project Objectives

- Develop a binary speech classification model.
- Transform audio recordings into log-Mel spectrograms.
- Apply a pretrained Audio Spectrogram Transformer.
- Fine-tune AST for dysarthric and typical speech classification.
- Evaluate performance using standard classification metrics.
- Apply Integrated Gradients to explain model predictions.
- Visualize influential spectrogram regions using attribution heatmaps.

# 03. System Architecture

<div align="center">

### From Raw Audio to Explainable Predictions

</div>

```text
             TORGO AUDIO DATASET
                      |
                      v
              AUDIO PREPROCESSING
                      |
                      v
              LOG-MEL SPECTROGRAM
                      |
                      v
               2D PATCH CREATION
                      |
                      v
                PATCH EMBEDDINGS
                      |
                      v
              AST TRANSFORMER
               SELF-ATTENTION
                      |
                      v
              BINARY CLASSIFICATION
                      |
             +--------+--------+
             |                 |
             v                 v
         DYARTHRIC          TYPICAL
           SPEECH            SPEECH
             |                 |
             +--------+--------+
                      |
                      v
             INTEGRATED GRADIENTS
                      |
                      v
              XAI ATTRIBUTION MAP
```

# 04. Audio Processing

Raw speech recordings are converted into a suitable numerical representation before being passed to the Transformer.

### Processing Steps

1. Load WAV audio recordings.
2. Convert audio into mono format.
3. Resample to a consistent sampling rate.
4. Normalize audio where appropriate.
5. Generate log-Mel spectrograms.

### Why Spectrograms?

A waveform represents changes in audio amplitude over time, whereas a spectrogram represents how frequency-related energy changes over time.

Log-Mel spectrograms provide a time-frequency representation that allows the model to learn useful patterns from speech signals.

# 05. Audio Spectrogram Transformer (AST)

The **Audio Spectrogram Transformer** is a Transformer-based architecture designed for audio classification.

Unlike conventional text Transformers, AST receives spectrogram patches rather than written words.

### How AST Works

- The log-Mel spectrogram is divided into two-dimensional patches.
- Each patch is converted into a numerical embedding.
- Positional information helps preserve patch locations.
- Transformer encoder layers apply self-attention.
- Contextual representations are used for classification.

Self-attention allows the model to learn relationships between different time-frequency regions of the audio representation.

# 06. Speech Classification

The model performs binary classification:

| Class | Meaning |
|---|---|
| Dysarthric Speech | Recording from a speaker with dysarthria |
| Typical Speech | Recording from a typical control speaker |

### Evaluation Metrics

The model is evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix
- Classification Report

**Evaluation results will be reported after actual model testing.**

Speaker-independent evaluation is important to assess generalization to previously unseen speakers and avoid speaker leakage.

# 07. Explainable AI — Integrated Gradients

A model prediction alone does not explain which parts of an input influenced its output.

To investigate this, the project applies **Integrated Gradients (IG)** using Captum.

### How It Works

Integrated Gradients calculates input attributions by accumulating gradients along a path between a baseline input and the actual input.

This produces attribution values that can be visualized as a heatmap over the spectrogram.

### What We Investigate

- Which time-frequency regions influence a prediction?
- Which regions contribute positively or negatively to the selected class score?
- How can attribution visualizations help us inspect model behaviour?

<div align="center">

**Explainability is not just about what the model predicts, but also about investigating why it predicts it.**

</div>

# 08. Technology Stack

<div align="center">

| Technology | Application |
|:---|:---|
| Python | Programming |
| PyTorch | Deep Learning |
| Hugging Face Transformers | AST Architecture |
| Librosa | Audio Processing |
| Captum | Integrated Gradients |
| NumPy | Numerical Computation |
| Scikit-learn | Model Evaluation |
| Matplotlib | Visualization |
| Streamlit | Application Interface, if used |

</div>

# 09. Application Demonstration

<div align="center">

### Application Preview

</div>

Add your actual application GIF here after uploading it to the repository.

```html
<div align="center">
  <img src="assets/demo.gif" width="85%" alt="Application Demo"/>
</div>
```

### Example Visualizations

Once generated, add your actual project images here:

| Visualization | Description |
|:---|:---|
| Spectrogram | Log-Mel audio representation |
| Confusion Matrix | Classification performance |
| Integrated Gradients | Model attribution heatmap |

# 10. Repository Structure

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
│   ├── spectrogram.png
│   └── integrated_gradients.png
│
└── .gitignore
```

The structure above is a suggested layout. Adjust it to match the actual files in your repository.

# 11. Installation and Usage

### Step 1 — Clone the Repository

```bash
git clone https://github.com/YOUR-USERNAME/Explainable-Dysarthric-Speech-Classification.git
```

### Step 2 — Enter the Project Directory

```bash
cd Explainable-Dysarthric-Speech-Classification
```

### Step 3 — Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4 — Run the Application

For a Streamlit implementation:

```bash
streamlit run app.py
```

Use the actual entry point and launch command of your application.

### Dataset Setup

This project uses the TORGO Speech Database.

The original recordings are not included in this repository. Obtain the dataset through its authorized distribution source and configure the dataset path according to the project instructions.

# 12. Limitations and Responsible Use

- TORGO contains a relatively small number of speakers.
- Recording conditions and speaker characteristics may influence model predictions.
- Speaker-independent evaluation is essential for meaningful generalization assessment.
- Integrated Gradients provides model attribution, not proof of medically meaningful acoustic causes.
- Further testing on independent datasets is necessary before making broader claims.

**This is an experimental academic speech classification project, not a clinical diagnostic tool.**

# 13. Future Improvements

- Evaluate generalization on additional speech datasets.
- Explore alternative Transformer architectures.
- Improve speaker-independent evaluation.
- Investigate additional Explainable AI methods.
- Develop more informative audio visualization tools.
- Explore potential applications in speech technology research.

# 14. Author

<div align="center">

### Sara Jahangir

**BS Artificial Intelligence**

Machine Learning | Deep Learning | Transformers | Explainable AI

</div>

---

<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:101828,50:164E63,100:0891B2&height=120&section=footer" width="100%"/>

**Exploring the relationship between speech, intelligence, and explainable machine learning.**

*Developed for academic and educational research.*

</div>
