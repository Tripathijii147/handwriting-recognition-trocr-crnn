# Cursive Handwriting Recognition — CNN-BiLSTM

> **Research at IIT Roorkee** | 97.01% Test Accuracy

## Overview
End-to-end OCR system for cursive handwriting using CNN-BiLSTM, trained on 80,850 labeled samples with custom preprocessing and augmentation pipeline.

## Results
| Metric        | Value      |
|---------------|------------|
| Test Accuracy | **97.01%** |
| Test Loss     | 0.1214     |
| Samples       | 80,850     |

## Architecture
```
Input Image → CNN Feature Extractor → BiLSTM → CTC Decoder → Text
```

## Tech Stack
`Python` `TensorFlow` `Keras` `CNN` `BiLSTM` `OpenCV` `NumPy`

## Author
**Saket Tripathi** | ML Intern, IIT Roorkee
[LinkedIn](https://linkedin.com/in/saket-tripathi-178819286) | [GitHub](https://github.com/saket-tripathi)
