# Kaggle Writeup: RETINA AI - Predict Student Dropout Risk

## 1. Participant Details
- **Project Title**: Tabular Deep Learning for Student Dropout Risk Prediction
- **Participant Name**: [Your Name]
- **Kaggle Username**: [Your_Username_BranchName] *(e.g., Rahul_AIML)*
- **Branch and Year**: [Your Branch], [Your Year]

## 2. Problem Understanding
Student dropout is a major challenge for educational institutions. The goal of this project is to accurately classify students into **Risk Categories** for dropping out. While the competition originally mentioned three risk categories and multimodal data (Time-Series, NLP), the provided dataset `students_df_cleaned.csv` consists of tabular data with two target classes (`0` and `1`). Thus, this approach focuses on maximizing predictive performance using the available tabular academic and demographic data through a robust deep learning pipeline.

## 3. Data Preprocessing Steps
- **Tabular Data**: Continuous and categorical features were passed through a `StandardScaler` to ensure zero mean and unit variance.
- **Data Split**: The dataset was randomly split into an 80/20 train/validation set using PyTorch's `random_split`.
- **Handling Modalities**: Since only the tabular dataset was provided, the time-series and NLP branches of the multimodal architecture were supplied with mock zero-tensors to satisfy the network topology while focusing the learning entirely on the tabular features.

## 4. Feature Engineering
The model leverages all 33 available features, including previous qualifications, curricular units (enrolled, approved, evaluated, grade) across two semesters, and macroeconomic indicators like Unemployment rate, Inflation rate, and GDP. The neural network's early layers implicitly handle feature interactions and engineering.

## 5. Model Architecture / Approach
Our approach leverages a **Deep Learning Architecture** designed for expandability:
- **Tabular Branch**: A fully connected PyTorch Multi-Layer Perceptron (MLP) with Batch Normalization (128 units) and Dropout (0.3) to process the 33 demographic and academic features.
- **Time-Series & NLP Branches**: Designed as LSTM and Global Average Pooling branches, but held constant given the provided data.
- **Fusion & Classification**: The outputs are concatenated and passed through a final classification dense network (128 units, ReLU, Dropout 0.4) to predict the binary target classes.

### Model Architecture Diagram
```mermaid
graph TD
    A[Tabular Features: 33 dims] --> B[Dense 128 + BatchNorm + ReLU]
    B --> C[Dropout 0.3]
    C --> D[Dense 64 + BatchNorm + ReLU]
    
    E[Time-Series Data] --> F[LSTM + Dense 64]
    G[NLP Data] --> H[Embedding + GlobalAvgPool + Dense 64]
    
    D --> I[Concatenate 192 dims]
    F -.-> I
    H -.-> I
    
    I --> J[Dense 128 + ReLU + Dropout 0.4]
    J --> K[Dense 2 Outputs]
```

### Workflow Diagram
```mermaid
graph LR
    Raw[students_df_cleaned.csv] --> Scale[StandardScaler]
    Scale --> Split[80/20 Train/Val Split]
    Split --> Loader[PyTorch DataLoader]
    Loader --> Model[DropoutPredictionModel]
    Model --> Loss[CrossEntropyLoss]
    Loss --> Opt[Adam Optimizer]
```

## 6. Evaluation Methodology
- **Validation Strategy**: 80/20 split.
- **Metrics**: **Accuracy** and **Macro F1-Score**.
- **Optimization**: The model employed the Adam optimizer with a learning rate of 1e-3 and Cross-Entropy Loss.
- **Early Stopping**: Implemented with a patience of 3 epochs based on the validation F1-score to prevent overfitting and checkpoint the best weights.

## 7. Results and Observations
- **Validation Accuracy**: ~89.39%
- **Validation F1-Score**: ~0.8877
- **Observations**: The tabular academic data alone (especially curricular units and grades) holds significant predictive power for student dropout risk. The model rapidly converges within the first few epochs, achieving a high validation accuracy of ~89%, demonstrating the effectiveness of the Batch Normalization and Dropout regularization layers in preventing overfitting on the structured data.

### Results Screenshots & Performance Visualizations
*(Note: To view these images, refer to the files generated in the `models/` directory)*

**Training Curves (Loss and Accuracy):**
![Training Curves](../models/training_curves.png)

**Confusion Matrix:**
![Confusion Matrix](../models/confusion_matrix.png)

## 8. Conclusion
The deep learning approach successfully utilized the structured tabular data to predict student dropout risk with an accuracy of ~89%. By leveraging this model, educational institutions can proactively identify at-risk students based on their academic performance and demographic indicators, providing timely intervention to improve retention rates.

---

### Links & Attachments
- **Project Link**: [Insert GitHub Repository Link or Kaggle Notebook Link]
- **Google Form**: Submitted.
- **Prediction File**: Submitted on Kaggle.
