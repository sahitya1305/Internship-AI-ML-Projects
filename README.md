# AI/ML Internship Projects

This repository contains two AI/ML projects developed as part of my internship, focusing on machine learning, computer vision, data processing, model evaluation, and real-world application development.

---

## Projects

### 1. AIML-01 — Real-Time Financial Fraud Detection Platform

A machine learning-based financial fraud detection platform designed to identify suspicious transactions, assess risk, and support fraud investigation through a monitoring dashboard.

**Key components**
- Transaction data generation and preprocessing
- Feature engineering
- XGBoost-based fraud classification
- Fraud risk scoring and rule-based analysis
- Transaction monitoring dashboard
- Fraud alerts and case investigation
- Graph-based transaction relationship analysis
- API and streaming simulation
- Model monitoring and retraining workflow

**Model results (synthetic dataset)**

| Metric | Score |
|---|---:|
| PR-AUC | 0.942 |
| F1 Score | 0.866 |
| Recall | 0.847 |

**Testing:** 75 tests passed.

---

### 2. AIML-04 — Autonomous Driving Perception Stack

A computer vision prototype exploring autonomous driving perception and obstacle-response simulation using image processing, object detection, tracking, lane detection, and depth estimation.

**Key components**
- Object detection and tracking pipeline
- OpenCV-based lane detection
- Monocular depth estimation components
- Obstacle detection and response simulation
- ONNX model export and CPU performance evaluation
- ROS 2 workspace and demonstration artifacts
- Synthetic driving data and test scenarios

**Validation**
- Synthetic driving scenarios tested
- Obstacle-response simulations evaluated
- Classical lane detection tested
- ONNX CPU benchmark performed

Some integrations and real-world validations remain incomplete and are documented within the project.

---

## Technologies Used

**Programming:** Python

**Machine Learning:** XGBoost, Scikit-learn, PyTorch

**Computer Vision:** OpenCV, YOLO, ONNX

**Backend & APIs:** FastAPI

**Data & Analytics:** Pandas, NumPy, SQLite

**Visualization:** Streamlit, Matplotlib

**Tools:** Git, GitHub, Docker, ROS 2

---

## Repository Structure

```text
Internship-AI-ML-Projects/
│
├── AIML-01-Financial-Fraud-Detection/
│   ├── app/
│   ├── backend/
│   ├── src/
│   ├── models/
│   ├── tests/
│   └── docs/
│
├── AIML-04-Autonomous-Driving/
│   ├── src/
│   ├── models/
│   ├── datasets/
│   ├── ros2_ws/
│   ├── outputs/
│   ├── tests/
│   └── docs/
│
└── README.md
```

---
---

## Project Documentation & Demos

### AIML-01 — Financial Fraud Detection
- [Project README](AIML-01-Financial-Fraud-Detection/README.md)
- [Presentation](AIML-01-Financial-Fraud-Detection/docs/presentations/AIML-01_Financial_Fraud_Detection_Presentation.pptx)
- [Demo Video](https://drive.google.com/file/d/1eZtQFC626rCZQbnnKWXY1AY1gjfLMh50/view?usp=sharing)

### AIML-04 — Autonomous Driving
- [Project README](AIML-04-Autonomous-Driving/README.md)
- [Presentation](AIML-04-Autonomous-Driving/docs/presentations/AIML-04_Autonomous_Driving_Presentation.pptx)
- [Perception Pipeline Demo](AIML-04-Autonomous-Driving/outputs/videos/synthetic_drive_perception_mosaic.mp4)
- [Stopped-Vehicle Simulation](AIML-04-Autonomous-Driving/outputs/videos/closed_loop_stopped.mp4)
- [Pedestrian Simulation](AIML-04-Autonomous-Driving/outputs/videos/closed_loop_pedestrian.mp4)
- [ROS 2 Demo](AIML-04-Autonomous-Driving/outputs/videos/ros2_demo_short.mp4)

----
## Notes

- Results are based on the datasets and testing environments documented in each project.
- Financial fraud metrics were obtained using synthetic data.
- Not all integrations have been validated in live or production environments.
- Individual project folders contain their own documentation, setup instructions, results, and limitations.

---

## Author

**Sahitya Vatsavayi**  
B.E. Computer Science & Engineering (AI & ML)