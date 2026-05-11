"""
train_model.py
==============
Treina uma rede MLP em float32 para classificação de gestos via IMU.
Dataset: sintético (4 classes de gestos, 6 features: ax,ay,az,gx,gy,gz)
Substitua a seção "DATASET" pelos seus dados reais.

Saída: models/model_float32.keras
"""

import os
os.environ["TF_USE_LEGACY_KERAS"] = "1"
import numpy as np
import tensorflow as tf
from tensorflow import keras
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import pickle

# ── Configuração ──────────────────────────────────────────────────────────────
SEED        = 42
NUM_CLASSES = 4          # gestos: repouso, giro, tremor, toque
NUM_SAMPLES = 2000       # amostras por classe
FEATURES    = 6          # ax, ay, az, gx, gy, gz
EPOCHS      = 80
BATCH_SIZE  = 32
OUTPUT_DIR  = "models"

np.random.seed(SEED)
tf.random.set_seed(SEED)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── DATASET ───────────────────────────────────────────────────────────────────
# Substitua este bloco pela leitura do seu CSV real, por exemplo:
#   import pandas as pd
#   df = pd.read_csv("data/imu_gestures.csv")
#   X = df[["ax","ay","az","gx","gy","gz"]].values
#   y = df["label"].values

def gerar_dataset_sintetico():
    """
    Gera dados IMU sintéticos com 4 classes distintas.
    Cada classe tem média e desvio padrão diferentes por feature.
    """
    params = [
        # (media_ax, media_ay, media_az, media_gx, media_gy, media_gz)
        (0.0,  0.0,  9.8,  0.0,  0.0,  0.0),   # classe 0: repouso
        (5.0, -3.0,  9.5,  2.0, -1.5,  0.5),   # classe 1: giro lateral
        (0.5,  0.5,  8.0,  8.0,  8.0,  8.0),   # classe 2: tremor
        (9.0,  1.0, 10.5, -0.5,  0.5, -0.5),   # classe 3: toque
    ]
    X_list, y_list = [], []
    for label, (max_, may, maz, mgx, mgy, mgz) in enumerate(params):
        noise = 0.8
        samples = np.column_stack([
            np.random.normal(max_, noise, NUM_SAMPLES),
            np.random.normal(may, noise, NUM_SAMPLES),
            np.random.normal(maz, noise, NUM_SAMPLES),
            np.random.normal(mgx, noise * 2, NUM_SAMPLES),
            np.random.normal(mgy, noise * 2, NUM_SAMPLES),
            np.random.normal(mgz, noise * 2, NUM_SAMPLES),
        ])
        X_list.append(samples)
        y_list.append(np.full(NUM_SAMPLES, label))
    return np.vstack(X_list), np.concatenate(y_list)

print("Gerando dataset...")
X, y = gerar_dataset_sintetico()
print(f"  Shape X: {X.shape} | Classes: {np.unique(y)}")

# ── Pré-processamento ─────────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=SEED, stratify=y
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test  = scaler.transform(X_test)

# Salva o scaler para uso no generate_header.py (dataset representativo)
with open(os.path.join(OUTPUT_DIR, "scaler.pkl"), "wb") as f:
    pickle.dump(scaler, f)
print(f"  Scaler salvo em {OUTPUT_DIR}/scaler.pkl")

# ── Modelo MLP ────────────────────────────────────────────────────────────────
# Arquitetura leve: adequada para MCUs após quantização
# RAM estimada após INT8: ~10-20 KB para o tensor arena
model = keras.Sequential([
    keras.layers.Input(shape=(FEATURES,)),
    keras.layers.Dense(32, activation="relu"),
    keras.layers.Dense(16, activation="relu"),
    keras.layers.Dense(NUM_CLASSES, activation="softmax"),
], name="gesto_imu_mlp")

model.summary()

# ── Treinamento ───────────────────────────────────────────────────────────────
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-3),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

callbacks = [
    keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True),
    keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=5, verbose=1),
]

print("\nIniciando treinamento...")
history = model.fit(
    X_train, y_train,
    validation_split=0.15,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=callbacks,
    verbose=1,
)

# ── Avaliação ─────────────────────────────────────────────────────────────────
loss, acc = model.evaluate(X_test, y_test, verbose=0)
print(f"\nResultado no teste — Loss: {loss:.4f} | Acurácia: {acc*100:.2f}%")

# ── Salvar ────────────────────────────────────────────────────────────────────
model_path = os.path.join(OUTPUT_DIR, "model_float32.keras")
model.save(model_path)
print(f"Modelo salvo em: {model_path}")

# Salva também os dados de teste para uso no benchmark
np.save(os.path.join(OUTPUT_DIR, "X_test.npy"), X_test)
np.save(os.path.join(OUTPUT_DIR, "y_test.npy"), y_test)
print(f"Dados de teste salvos em {OUTPUT_DIR}/")
print("\nPróximo passo: execute convert_ptq.py e convert_qat.py")
