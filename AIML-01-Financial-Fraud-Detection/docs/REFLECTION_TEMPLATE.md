# Individual Reflection

**Name / ID:** Sahitya Vatsavayi  
**Project:** AIML-01 – Financial Fraud Detection  
**Date:** November 2026

### 1. My contribution
I worked on developing a machine learning-based financial fraud detection platform. My work involved data preprocessing, feature engineering, model development using XGBoost, evaluation of model performance, and building supporting components such as the API, dashboard, transaction monitoring, and retraining workflows.

### 2. Technical decisions I can justify
I used machine learning techniques for fraud classification and evaluated the model using metrics such as Precision-Recall AUC, F1-score, and recall because fraud detection involves class imbalance. The system also incorporates transaction-related features and hybrid scoring to support fraud identification.

### 3. Biggest challenge and how I solved it
One of the main challenges was handling imbalanced transaction data and identifying fraudulent transactions without relying solely on accuracy. I addressed this by evaluating the model using multiple metrics and examining the trade-off between detecting fraud and generating false alerts.

### 4. What the results do and do not show
The model achieved a PR-AUC of 0.942, an F1-score of 0.866, and a recall of 0.847 on the synthetic dataset used in the project. These results demonstrate the system's performance under the tested conditions but do not establish equivalent performance on real financial transactions.

### 5. What I verified myself vs what I only read
I verified the core machine learning pipeline, project components, and test results. Some advanced infrastructure components, including Kafka streaming, Kubernetes deployment, Feast integration, and graph neural network implementation, were not fully verified as live production implementations. Graph-based analysis uses heuristics rather than a trained GNN.

### 6. Ethics and risk
Fraud detection systems can incorrectly flag legitimate transactions, causing inconvenience or financial difficulties for customers. Real-world deployment must consider bias, data privacy, security, transparency, and false positives. Human review should be available for important decisions rather than relying entirely on automated predictions.

### 7. What I would do next
I would test the system using real-world transaction data, improve feature engineering, tune thresholds to reduce false positives, validate the monitoring and retraining process, and deploy the platform in a controlled environment with proper security and monitoring.

### 8. Skills gained
I gained experience in machine learning classification, data preprocessing, feature engineering, model evaluation, API development, dashboard integration, testing, fraud detection concepts, and understanding the role of MLOps in machine learning systems.

### 9. Questions I could not answer yet
I still need to explore how the system would perform under real-world data drift, how to optimize fraud detection thresholds for different transaction types, and how to fully implement and validate large-scale streaming and deployment infrastructure.
