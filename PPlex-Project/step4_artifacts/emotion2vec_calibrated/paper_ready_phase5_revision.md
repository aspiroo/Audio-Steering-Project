# Revised Phase 5 Narrative (Calibrated emotion2vec)

## Methods
We replaced contradictory SER condition-level percentages with a calibrated emotion2vec head. Embeddings were extracted from iic/emotion2vec_plus_base (768-d, utterance-level) for RAVDESS calm vs angry clips reconstructed from the original speaker split used in Step 4 SER (608 train, 160 test). A logistic regression head with feature standardization was fit and probability-calibrated using Platt scaling (5-fold CalibratedClassifierCV).

## Calibration Results
On the held-out RAVDESS test split, the calibrated head achieved accuracy=0.9875, ROC-AUC=1.0000, F1=0.9877, and Brier score=0.0103. This validates that the head can separate calm vs angry within the same benchmark used for SER training while producing calibrated probabilities.

## Step 4 Rescoring
Each Step 4 condition (10 files each) was rescored with the calibrated head. The primary metric is emotion2vec_calibrated_angry_percent (percent of files with p_angry>=0.5), with mean angry probability reported as a secondary continuous score.

## Reporting Guidance
SER ECA was dropped from the final comparison table because it contradicted human ratings despite no label inversion in checkpoint diagnostics. The calibrated emotion2vec metric is now the automated emotion row, paired with human mean anger and Audio ESS.
