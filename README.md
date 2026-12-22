<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:0F2027,50:203A43,100:2C5364&height=200&section=header&text=Explainable%20Speech%20AI&fontSize=38&fontColor=ffffff&animation=fadeIn&fontAlignY=38" width="100%"/>

<a href="https://git.io/typing-svg">
<img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=500&size=19&duration=3000&pause=1000&color=36BCF7&center=true&vCenter=true&width=650&lines=Audio+Spectrogram+Transformer;Dysarthric+Speech+Classification;Explainable+AI+with+Integrated+Gradients" alt="Typing SVG"/>
</a>

<br>

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![Transformers](https://img.shields.io/badge/HuggingFace-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)
![XAI](https://img.shields.io/badge/Explainable_AI-8A2BE2?style=for-the-badge)

</div>
# Explainable Transformer-Based Dysarthric Speech Classification

<p align="center">
  <strong>Audio Spectrogram Transformer (AST) | Speech Classification | Explainable AI</strong>
</p>

<p align="center">
  An experimental deep learning application for classifying dysarthric and typical speech using audio spectrograms and interpreting model predictions through Integrated Gradients.
</p>

---
<div align="center">

## PROJECT PIPELINE

</div>

```text
       AUDIO RECORDINGS
              |
              v
      AUDIO PREPROCESSING
              |
              v
      LOG-MEL SPECTROGRAM
              |
              v
       PATCH EMBEDDINGS
              |
              v
      AST TRANSFORMER
              |
              v
     SPEECH CLASSIFICATION
              |
              v
      INTEGRATED GRADIENTS
              |
              v
       XAI HEATMAP
       
## 3. Add an animated project demonstration

Once your application is working, record a short screen demonstration and save it as:

`assets/demo.gif`

Then insert this into your README:

```html
<div align="center">

## APPLICATION DEMONSTRATION

<img src="assets/demo.gif" width="85%" alt="Application demonstration"/>

</div>
<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:0F2027,50:203A43,100:2C5364&height=120&section=footer"/>

**Exploring Speech Intelligence Through Transformers and Explainable AI**

Developed by Sara Jahangir

</div>


## Project Overview

Speech is an important form of human communication, but neurological and motor speech disorders can affect how individuals produce and articulate speech.

This project explores the application of Transformer-based deep learning to distinguish between **dysarthric speech** and **typical speech** using the TORGO speech dataset.

The system uses the **Audio Spectrogram Transformer (AST)** to learn patterns from speech representations and applies **Integrated Gradients** as an Explainable AI technique to visualize which regions of the input spectrogram influence the model's predictions.

The goal is not only to perform classification but also to make the model's behaviour more understandable.

## Project Objectives

- Develop a binary speech classification system.
- Represent speech recordings using log-Mel spectrograms.
- Apply a pretrained Audio Spectrogram Transformer.
- Fine-tune the Transformer for dysarthric and typical speech classification.
- Evaluate classification performance using standard ML metrics.
- Apply Explainable AI to investigate model predictions.
- Visualize important time-frequency regions using attribution heatmaps.

## System Architecture

<p align="center">
  <em>Audio Processing → Spectrogram Representation → Transformer Learning → Classification → Explainability</em>
</p>

### 1. Audio Input

Speech recordings are obtained from the TORGO speech database.

### 2. Audio Preprocessing

Audio recordings undergo preprocessing to ensure consistent input:

- Conversion to mono audio.
- Resampling.
- Audio normalization.
- Log-Mel spectrogram generation.

### 3. Spectrogram Representation

Audio is transformed into a log-Mel spectrogram, representing how frequency-related energy patterns change over time.

### 4. Transformer-Based Classification

The Audio Spectrogram Transformer (AST) processes spectrogram patches through Transformer encoder layers.

Self-attention allows the model to learn relationships between different regions of the spectrogram.

### 5. Binary Classification

The trained model predicts one of two categories:

| Class | Description |
|---|---|
| Dysarthric Speech | Speech from a speaker with dysarthria |
| Typical Speech | Speech from a control speaker |

### 6. Explainable AI

Integrated Gradients is applied to investigate the contribution of input regions to the selected model prediction.

Attribution heatmaps provide a visual explanation of the model's behaviour.

## Explainable AI: Integrated Gradients

A classification result alone does not tell us which input features influenced a model's decision.

To address this, the project uses **Integrated Gradients (IG)**.

Integrated Gradients attributes the model's output to input features by examining gradients along a path between a baseline input and the actual input.

The resulting attribution visualization can help identify time-frequency regions that contributed to a prediction.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| PyTorch | Deep learning framework |
| Hugging Face Transformers | Pretrained AST architecture |
| Librosa | Audio processing |
| Captum | Integrated Gradients |
| NumPy | Numerical operations |
| Scikit-learn | Model evaluation |
| Matplotlib | Data visualization |
| Streamlit | Application interface, if used |

## Model Evaluation

The classification system can be evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix
- Classification Report

Speaker-independent evaluation is important to assess whether the model generalizes to speakers it has not encountered during training.

**Experimental results and evaluation visualizations will be added here after the final model evaluation.**

## Application Screenshots

Screenshots of the application interface, spectrogram visualizations, classification predictions, and Integrated Gradients explanations will be included here.

<!-- Add your actual screenshots here after uploading them to the repository. -->

## Project Structure

The repository contains the application source code, model-related files, notebook, and visualizations.

The exact folder structure may vary depending on the implementation.

## Installation and Usage

### 1. Clone the repository

```bash
git clone https://github.com/YOUR-USERNAME/Explainable-Dysarthric-Speech-Classification.git
```

### 2. Navigate to the project directory

```bash
cd Explainable-Dysarthric-Speech-Classification
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the application

Use the actual application entry point and launch command provided in the project.

For example, if the application uses Streamlit:

```bash
streamlit run app.py
```

## Dataset Information

This project uses the **TORGO Speech Database**, which contains speech recordings from individuals with dysarthria and typical control speakers.

The dataset is not included in this repository.

Users must obtain access through the authorized dataset distribution source and follow the applicable usage and licensing conditions.

## Limitations and Responsible Use

- The number of speakers in TORGO is limited.
- Results may be influenced by speaker characteristics and recording conditions.
- Speaker-independent evaluation is necessary for meaningful generalization assessment.
- Integrated Gradients provides model attribution, not proof of medically meaningful acoustic causes.
- The system is an experimental research application and is not intended for clinical diagnosis.

## Future Improvements

- Evaluate generalization on additional speech datasets.
- Explore more robust speaker-independent evaluation.
- Investigate alternative Transformer architectures.
- Improve model explainability and visualization.
- Explore real-world speech assessment applications through appropriate clinical validation.

## Author

**Sara Jahangir**

BS Artificial Intelligence

## Academic Project

Developed as a Machine Learning project exploring Transformer architectures and Explainable Artificial Intelligence for speech classification.

---

<p align="center">
  <strong>Understanding Speech Through Transformers and Explainable AI</strong>
</p>
