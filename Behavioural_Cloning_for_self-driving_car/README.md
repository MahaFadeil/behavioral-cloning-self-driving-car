# Behavioral Cloning for End-to-End Self-Driving Car Control

## Overview
This project implements an end-to-end self-driving car model using behavioral cloning. A convolutional neural network was trained to predict steering angles from front-camera driving images collected using the Udacity self-driving car simulator.

## Motivation
Autonomous driving requires a connection between perception and control. Behavioral cloning provides a supervised learning approach where a model learns to imitate human driving behavior from recorded image-steering data.

## Dataset
The project uses driving-log data from the Udacity self-driving car simulator. Each sample includes camera images and steering-angle labels.

The dataset is not included in this repository because of file size. The notebook shows how the data was loaded and processed.

## Methodology
The workflow includes:

1. Loading simulator driving-log data
2. Cleaning image paths
3. Visualizing steering-angle distribution
4. Reducing steering bias toward straight driving
5. Using center, left, and right camera images with steering correction
6. Applying data augmentation:
   - panning
   - zooming
   - brightness changes
   - horizontal flipping
7. Preprocessing images:
   - cropping irrelevant image regions
   - converting RGB to YUV
   - Gaussian blurring
   - resizing to 200 x 66 pixels
   - normalizing pixel values
8. Training an NVIDIA-inspired CNN architecture
9. Evaluating validation loss and steering prediction performance

## Model Architecture
The model is based on a convolutional neural network inspired by NVIDIA's end-to-end driving architecture. It includes convolutional layers followed by fully connected layers and outputs a continuous steering-angle prediction.

## Tools and Libraries
- Python
- TensorFlow / Keras
- OpenCV
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- imgaug

## Results
The trained model was evaluated using validation mean squared error and integrated with the Udacity simulator for autonomous driving demonstration.

## Repository Structure
```text
behavioral-cloning-self-driving-car/
├── notebooks/
│   └── behavioral_cloning_self-driving_car.ipynb
├── results/
│   ├── steering_distribution.png
│   ├── augmented_sample.png
│   ├── preprocessing_sample.png
│   └── training_validation_loss.png
├── src/
│   └── models.py
│	└── visualization.py
│	└── drive.py
├── requirements.txt
└── README.md