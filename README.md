# Emotion Steering in Full-Duplex Speech Language Models

A comparative investigation into the representation, manipulation
and generation of emotional speech in full-duplex speech language
models through activation engineering and interpretability methods.

The project investigates whether emotional characteristics can
be identified within internal model representations and
subsequently manipulated during inference without modifying
the underlying model weights.

## Research Objectives

- Investigate how speech language models represent emotional
  information across transformer layers.
- Examine the relationship between linguistic and acoustic
  representations of emotion.
- Evaluate the effectiveness of inference-time activation steering.
- Investigate the relationship between emotional expression
  and semantic coherence.
- Compare steering behavior across different speech model
  architectures.

## Models Investigated

| Model | Precision | Research Focus |
|---|---|---|
| Moshi 7B | BF16 | Activation steering and interpretability |
| PersonaPlex | 4-bit | Comparative speech steering experiments |

## Methodology

The project explores several complementary techniques.

- Contrastive Activation Addition (CAA)
- Linear probing
- Layer-wise representation analysis
- Principal Component Analysis (PCA)
- Cosine similarity analysis
- Neuron-level activation analysis
- Speech emotion recognition
- Semantic coherence evaluation

## Experimental Findings

The Moshi experiments suggest that emotional information
can be represented differently across linguistic and acoustic
activation spaces.

The effectiveness of activation steering varies across
emotional categories. Experiments also indicate that
near-orthogonal steering vectors can interact when applied
simultaneously during speech generation.

These findings motivate further investigation into the
relationship between internal representations and observable
acoustic behavior.

## Repository Structure

| Directory | Description |
|---|---|
| [Moshi-bf16](./Moshi-bf16) | Moshi experiments, evaluation results and interpretability analysis |
| [Personaplex-4bit](./Personaplex-4bit) | PersonaPlex experiments and comparative analysis |

## My Contributions

I was responsible for the Moshi component of this research
project and contributed to the shared experimental methodology
used in the PersonaPlex experiments.

My work included:

- Designing and conducting Moshi activation steering experiments.
- Extracting and analyzing intermediate transformer activations.
- Constructing emotion-specific steering vectors.
- Evaluating linguistic and acoustic steering strategies.
- Conducting layer-wise and neuron-level representation analysis.
- Investigating steering vector geometry using PCA.
- Evaluating generated speech under different steering conditions.

## Technologies

Python, PyTorch, NumPy, Scikit-learn, Matplotlib,
Hugging Face, CUDA and Jupyter Notebooks.

## Documentation

Detailed experimental procedures, observations and execution
instructions are available in the respective model directories.

## Research Status

This repository contains experimental research conducted
as part of an academic project at North South University.

Further validation is required to establish the generalizability
of the experimental findings.

## Acknowledgements

This repository is a personal fork of the collaborative
CSE465 Audio Steering project.

[Original Repository](https://github.com/SadmanSkb55/CSE-465-1-Audio-Steering-Project)
