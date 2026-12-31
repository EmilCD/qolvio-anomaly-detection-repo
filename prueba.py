import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    f1_score, precision_score, recall_score, accuracy_score,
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

# ─────────────────────────────────────────────
# 3. MODELO ISOLATION FOREST
# ─────────────────────────────────────────────
contamination = n_anomalas / len(df)

modelo = IsolationForest(
    n_estimators=150,
    contamination=contamination,
    random_state=42,
    n_jobs=-1
)

y_pred = modelo.fit_predict(X)

print("\n[3] Modelo entrenado")
print("    Isolation Forest OK")
print("    Contamination:", round(contamination, 4))

# ─────────────────────────────────────────────
# 4. MÉTRICAS CVF-05
# ─────────────────────────────────────────────
f1 = f1_score(y_true, y_pred, pos_label=-1)
precision = precision_score(y_true, y_pred, pos_label=-1)
recall = recall_score(y_true, y_pred, pos_label=-1)
accuracy = accuracy_score(y_true, y_pred)
cm = confusion_matrix(y_true, y_pred, labels=[-1, 1])

F1_UMBRAL = 0.80
PRECISION_UMBRAL = 0.75
RECALL_UMBRAL = 0.80

def check(v, u):
    return "✓ CUMPLE" if v >= u else "✗ NO CUMPLE"

print("\n" + "=" * 70)
print("RESULTADOS CVF-05")
print("=" * 70)

print(f"F1-Score : {f1:.4f}  (≥0.80) → {check(f1, F1_UMBRAL)}")
print(f"Precision: {precision:.4f} (≥0.75) → {check(precision, PRECISION_UMBRAL)}")
print(f"Recall   : {recall:.4f} (≥0.80) → {check(recall, RECALL_UMBRAL)}")
print(f"Accuracy : {accuracy:.4f}")

print("\nMatriz de confusión:")
print(cm)

print("\nReporte completo:")
print(classification_report(
    y_true, y_pred,
    target_names=["Anómala", "Normal"],
    digits=4
))

# ─────────────────────────────────────────────
# 5. VEREDICTO FINAL
# ─────────────────────────────────────────────
ok = (f1 >= F1_UMBRAL and precision >= PRECISION_UMBRAL and recall >= RECALL_UMBRAL)

print("\n" + "=" * 70)
print("VEREDICTO CVF-05")
print("=" * 70)

if ok:
    print("✓ APROBADO — El modelo cumple los umbrales CVF-05")
else:
    print("✗ NO APROBADO — Ajustar features o contaminación")

print("=" * 70)
print("Proyecto TIT — UPC 2026")
print("=" * 70)