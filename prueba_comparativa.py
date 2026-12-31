import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    f1_score, precision_score, recall_score,
    classification_report, confusion_matrix
)
import warnings

warnings.filterwarnings("ignore")

print("=" * 70)
print("VALIDACIÓN CVF-05 — DETECCIÓN DE ANOMALÍAS TRANSACCIONALES")
print("Sistema de Pago TIT — Lima Metropolitana")
print("Modelo: Isolation Forest (CRISP-DM)")
print("=" * 70)

# ─────────────────────────────────────────────
# 1. DATASET SINTÉTICO REALISTA (SEGÚN TU MODELO)
# ─────────────────────────────────────────────
np.random.seed(42)

n_normal = 300
n_anomalas = 40

# ---------------- NORMAL (VALIDACIONES REALES)
normal = pd.DataFrame({
    "monto": np.random.normal(3.5, 1.2, n_normal).clip(0.5, 10),

    # saldo consistente (antes > después)
    "saldo_anterior": np.random.normal(20, 10, n_normal).clip(0, 100),
    "saldo_posterior": np.random.normal(17, 10, n_normal).clip(0, 100),

    "hora": np.random.randint(6, 23, n_normal),
    "dia_semana": np.random.randint(0, 6, n_normal),

    # comportamiento normal: uso moderado
    "freq_tarjeta": np.random.randint(1, 5, n_normal),

    "es_noche": np.zeros(n_normal)
})

normal["label"] = 1

# ---------------- ANÓMALAS (FRAUDE / COMPORTAMIENTO RARO)
anomalas = pd.DataFrame({
    "monto": np.concatenate([
        np.random.choice([0.1, 0.2, 50, 80], 25),
        np.random.normal(12, 2, 15).clip(10, 20)
    ]),

    "saldo_anterior": np.random.normal(10, 5, n_anomalas),
    "saldo_posterior": np.random.normal(50, 20, n_anomalas),

    "hora": np.concatenate([
        np.random.randint(0, 5, 25),     # madrugada sospechosa
        np.random.randint(23, 24, 15)
    ]),

    "dia_semana": np.random.randint(0, 6, n_anomalas),

    # uso excesivo o raro
    "freq_tarjeta": np.random.randint(8, 25, n_anomalas),

    "es_noche": np.ones(n_anomalas)
})

anomalas["label"] = -1

# ─────────────────────────────────────────────
# 2. UNIR DATASET
# ─────────────────────────────────────────────
df = pd.concat([normal, anomalas], ignore_index=True)
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

features = [
    "monto",
    "saldo_anterior",
    "saldo_posterior",
    "hora",
    "dia_semana",
    "freq_tarjeta",
    "es_noche"
]

X = df[features]
y_true = df["label"]

print("\n[1] Dataset generado")
print("    Normal:", n_normal)
print("    Anómalas:", n_anomalas)
print("    Total:", len(df))

print("\n[2] Features del modelo:")
for f in features:
    print("   -", f)


# 3. COMPARACIÓN DE MODELOS
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

contamination = n_anomalas / len(df)

modelo_if = IsolationForest(n_estimators=150, contamination=contamination,
                            random_state=42, n_jobs=-1)
pred_if = modelo_if.fit_predict(X)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

modelo_lof = LocalOutlierFactor(n_neighbors=20, contamination=contamination)
pred_lof = modelo_lof.fit_predict(X_scaled)

modelo_svm = OneClassSVM(kernel="rbf", nu=contamination, gamma="scale")
pred_svm = modelo_svm.fit_predict(X_scaled)

def evaluar(nombre, pred):
    return {
        "Modelo": nombre,
        "Precision": precision_score(y_true, pred, pos_label=-1, zero_division=0),
        "Recall": recall_score(y_true, pred, pos_label=-1, zero_division=0),
        "F1": f1_score(y_true, pred, pos_label=-1, zero_division=0),
        "Accuracy": accuracy_score(y_true, pred),
        "Matriz": confusion_matrix(y_true, pred, labels=[-1, 1])
    }

resultados = [
    evaluar("Isolation Forest", pred_if),
    evaluar("Local Outlier Factor", pred_lof),
    evaluar("One-Class SVM", pred_svm)
]

print("\n" + "=" * 78)
print("COMPARACIÓN — MISMO DATASET CONTROLADO DE 340 TRANSACCIONES")
print("=" * 78)
print(f"{'Modelo':<24}{'Precision':>12}{'Recall':>10}{'F1':>10}{'Accuracy':>12}")
for r in resultados:
    print(f"{r['Modelo']:<24}{r['Precision']:>12.4f}{r['Recall']:>10.4f}{r['F1']:>10.4f}{r['Accuracy']:>12.4f}")

print("\nMATRICES DE CONFUSIÓN")
print("Formato [[TP anomalía, FN anomalía], [FP anomalía, TN normal]]")
for r in resultados:
    print(f"\n{r['Modelo']}")
    print(r["Matriz"])

mejor = max(resultados, key=lambda r: r["F1"])
print(f"\nMayor F1 en este escenario controlado: {mejor['Modelo']} ({mejor['F1']:.4f})")
print("\nNota: estos resultados corresponden únicamente al dataset sintético controlado;")
print("no constituyen validación con transacciones operacionales reales de ATU.")
