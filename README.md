# Plant Leaf Disease Detection using Deep Learning 🌿

## Project Overview

Plant Leaf Disease Detection is a deep learning-based image classification system that identifies diseases in plant leaves using Convolutional Neural Networks (CNN).

This model helps detect diseases at an early stage, allowing farmers and agricultural experts to take preventive measures and improve crop health.

---

## Objective

The objective of this project is to build an AI model capable of classifying plant leaf images into different disease categories.

The system can identify diseases in:

* Pepper Bell Leaves
* Potato Leaves
* Tomato Leaves

---

## Technologies Used

* Python
* TensorFlow / Keras
* NumPy
* CNN (Convolutional Neural Network)
* ImageDataGenerator
* Deep Learning

---

## Dataset

The dataset consists of plant leaf images categorized into **15 classes**.

### Classes

1. Pepper Bell - Bacterial Spot
2. Pepper Bell - Healthy
3. Potato - Early Blight
4. Potato - Late Blight
5. Potato - Healthy
6. Tomato - Bacterial Spot
7. Tomato - Early Blight
8. Tomato - Late Blight
9. Tomato - Leaf Mold
10. Tomato - Septoria Leaf Spot
11. Tomato - Spider Mites
12. Tomato - Target Spot
13. Tomato - Yellow Leaf Curl Virus
14. Tomato - Mosaic Virus
15. Tomato - Healthy

---

## Model Architecture

The CNN architecture contains:

* 4 Convolution Layers
* Max Pooling Layers
* Batch Normalization
* Dropout Layer
* Fully Connected Dense Layer
* Softmax Output Layer

### Input Shape

64 × 64 × 3 RGB image

### Output

15-class classification using Softmax

---

## Data Preprocessing

The following preprocessing techniques were used:

* Image Rescaling (1/255)
* Width Shift Augmentation
* Height Shift Augmentation
* Zoom Augmentation
* Horizontal Flip
* Image Resizing to 64×64

These techniques help improve model generalization and reduce overfitting.

---

## Training Details

* Optimizer: Adam
* Loss Function: Categorical Crossentropy
* Batch Size: 32
* Epochs: 7
* Callbacks Used:

  * Early Stopping
  * Model Checkpoint

---

## Project Structure

```bash
Plant-Leaf-Disease-Detection/
│
├── train/
├── val/
├── test/
├── model.json
├── model.weights.h5
├── train_model.py
├── predict.py
└── README.md
```

---

## How to Run

### Install Dependencies

```bash
pip install tensorflow keras numpy
```

### Train Model

```bash
python train_model.py
```

### Test Model

```bash
python predict.py
```

---

## Output

The model predicts the disease category of the input leaf image and returns the corresponding class label.

Example output:

```bash
Image Name: leaf1.jpg
Predicted Class: Tomato_Late_blight
```

---

## Applications

* Smart Agriculture
* Early Disease Detection
* Crop Monitoring
* AI-based Farming Assistance

---

## Future Improvements

* Improve model accuracy using transfer learning
* Deploy as web/mobile application
* Real-time disease detection using camera
* Expand dataset with more plant species

---

## Author

**Your Name**
Robotics and Automation Engineering Student
