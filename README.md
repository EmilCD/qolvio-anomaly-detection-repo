# qolvio-anomaly-detection-repo

Reproducibility package with Python scripts and synthetic dataset generation code for evaluating anomaly detection models (*Isolation Forest*, *Local Outlier Factor*, and *One-Class SVM*) in the **Qolvio** hybrid transit fare collection prototype (Metropolitan Lima public transport).

> **Data Privacy Notice:** No real ATU data or personal user information is included. All experiments run on a fully synthetic, reproducible dataset (`np.random.seed(42)`).

## Contents
- `prueba_comparativa.py`: Generates the controlled synthetic dataset (340 transactions: 300 normal, 40 anomalous) and compares *Isolation Forest*, *Local Outlier Factor*, and *One-Class SVM*.
- `prueba.py`: Evaluates *Isolation Forest* against the CVF-05 validation thresholds (`F1 >= 0.80`, `Precision >= 0.75`, `Recall >= 0.80`).
- `requirements.txt`: Exact Python dependencies used in the experiments (`numpy==2.4.6`, `pandas==3.0.3`, `scikit-learn==1.9.0`).

## How to Reproduce

1. Clone this repository and navigate into the folder:
   ```bash
   git clone [https://github.com/EmilCD/qolvio-anomaly-detection-repo.git](https://github.com/EmilCD/qolvio-anomaly-detection-repo.git)
   cd qolvio-anomaly-detection-repo
   ```

2. Install the dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Run the scripts:
   ```bash
   python prueba_comparativa.py
   python prueba.py
   ```
