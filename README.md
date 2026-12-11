# Image Classification of Happy and Sad Faces Using CNN on CPU and GPU

### PDC Lab Project  
**Muhammad Usman Shahid**

---

## Reproducibility

- Notebook: [main.ipynb](main.ipynb)
- Dependencies: [requirements.txt](requirements.txt)
- The benchmark values below are original coursework results, not independently reproduced. Hardware, library versions, sample size and warm-up affect timing.
- Expression labels describe the dataset categories, not a person's actual feelings or mental state.

## 📌 Objective

This project aims to build a **binary image classifier** using a **Convolutional Neural Network (CNN)** to distinguish between happy and sad facial expressions. The model is implemented in both **CPU (serial)** and **GPU (parallel)** environments. Key metrics such as training time, inference time, and classification accuracy are compared across the two environments.

---

## 🗂️ Dataset

The dataset consists of two labeled categories:

- `Label 0`: Happy faces  
- `Label 1`: Sad faces

Images are organized in separate folders under a unified directory.

---

## 🧹 Preprocessing

To enhance performance and minimize computational cost, the following steps are applied:

- **Grayscale Conversion**: Simplifies computation.
- **Resizing**: All images are resized to 64×64 pixels.
- **Normalization**: Pixel values are scaled between 0 and 1.
- **Splitting**: Dataset is split into 80% training and 20% testing sets.

---

## 🧠 CNN Model Architecture

The CNN model is lightweight and optimized for binary classification:

- `Conv2D`: 32 filters, 3×3 kernel, ReLU activation  
- `MaxPooling2D`: 2×2 pool size  
- `Flatten`: Converts 2D features to 1D  
- `Dense`: 64 units, ReLU activation  
- `Output Layer`: 1 unit, sigmoid activation  

> **Loss Function**: Binary Crossentropy  
> **Optimizer**: Adam  

---

## 🖥️ CPU Implementation

- TensorFlow is configured to run on CPU
- **Batch size**: 32  
- **Epochs**: 5  
- Time tracked using Python’s `time` module  
- Post-training evaluation on the test set

---

## ⚡ GPU Implementation

- Same architecture and parameters as CPU
- TensorFlow utilizes GPU via CUDA
- Training and inference times recorded as in CPU setup

---

## 📊 Performance Evaluation

The model is tested with varying sample sizes: **10, 20, 40, 80, 100**.

### Metrics:
- Training Time  
- Inference Time  
- Classification Accuracy  

**Speed-up** is calculated as:

```
Speed-up = CPU time / GPU time
```

---

## 📈 Tabular Results

| Size | Train Time (CPU) | Train Time (GPU) | Train Speed-up | Infer Time (CPU) | Infer Time (GPU) | Infer Speed-up | Accuracy (CPU) | Accuracy (GPU) |
|------|------------------|------------------|-----------------|------------------|------------------|----------------|----------------|----------------|
| 10   | 4.9467 s         | 3.8823 s         | 1.27            | 0.4657 s         | 1.4160 s         | 0.33           | 0.571          | 0.571          |
| 20   | 4.6270 s         | 2.3706 s         | 1.95            | 0.4159 s         | 0.4592 s         | 0.91           | 0.571          | 0.571          |
| 40   | 8.5885 s         | 3.6759 s         | 2.34            | 0.4709 s         | 0.4696 s         | 1.00           | 0.543          | 0.543          |
| 80   | 14.3782 s        | 3.2676 s         | 4.40            | 0.4606 s         | 0.6933 s         | 0.66           | 0.429          | 0.571          |
| 100  | 16.3011 s        | 3.7821 s         | 4.31            | 0.4541 s         | 0.6945 s         | 0.65           | 0.543          | 0.571          |

---

## 🧪 Summary Results

| Images | Serial Time (s) | Parallel Time (s) | Speed-up | Serial Accuracy | Parallel Accuracy |
|--------|------------------|-------------------|----------|------------------|--------------------|
| 10     | 7.1205           | 4.7976            | 1.48     | 0.50             | 0.50               |
| 20     | 4.6768           | 2.5953            | 1.80     | 0.50             | 0.50               |
| 40     | 5.3478           | 3.5337            | 1.51     | 0.50             | 0.50               |
| 80     | 9.8057           | 2.5814            | 3.80     | 0.50             | 0.50               |
| 100    | 12.7408          | 3.2574            | 3.91     | 0.65             | 0.70               |

---

## ✅ Conclusion

In the reported training benchmarks, GPU execution is faster than CPU execution, with training speed-ups of 1.27x to 4.40x. However, the separate inference results show rounded speed-ups of 0.33x to 1.00x: for these small samples, GPU inference is slower or approximately equal to CPU inference. Transfer and initialization overhead are possible contributors, but were not isolated by this experiment.

Reported classification accuracy is not identical across all runs, so the results do not establish equivalent model quality. For a stronger comparison, use the same dataset split, random seeds and model settings, record hardware and library versions, and repeat timed runs after warm-up. TensorFlow's GPU support allows the workload to run without writing custom CUDA kernels.

---
