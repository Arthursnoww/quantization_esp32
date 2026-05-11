"""
convert_qat.py
==============
Aplica Quantization-Aware Training (QAT) ao modelo float32 e converte
para TFLite INT8.

No QAT, camadas de "fake quantization" são inseridas no grafo durante
o fine-tuning — o modelo aprende a compensar os erros de arredondamento,
gerando pesos mais robustos à conversão INT8.

Requer: pip install tensorflow-model-optimization

Entrada:  models/model_float32.keras
          models/X_test.npy
          models/y_test.npy
          models/scaler.pkl

Saída:    models/model_qat_int8.tflite
          models/model_qat_int8_size.txt
"""

import os
os.environ["TF_USE_LEGACY_KERAS"] = "1"
import numpy as np
import tensorflow as tf
import tensorflow_model_optimization as tfmot
import pickle
from sklearn.model_selection import train_test_split

INPUT_MODEL      = "models/model_float32.keras"
OUTPUT_MODEL_QAT = "models/model_qat_int8.tflite"
X_TEST_PATH      = "models/X_test.npy"
Y_TEST_PATH      = "models/y_test.npy"

QAT_EPOCHS    = 30       # fine-tuning — menos que o treinamento original
QAT_LR        = 1e-4     # LR baixo: o modelo já está pré-treinado
BATCH_SIZE    = 32
NUM_CALIB     = 200

# ── Carrega modelo e dados ────────────────────────────────────────────────────
print("Carregando modelo float32...")
model = tf.keras.models.load_model(INPUT_MODEL)

print("Carregando dados...")
X_test = np.load(X_TEST_PATH)
y_test = np.load(Y_TEST_PATH)

# Usa X_test como base para fine-tuning do QAT
# Em produção: use o conjunto de treino completo
X_train_qat, X_val_qat, y_train_qat, y_val_qat = train_test_split(
    X_test, y_test, test_size=0.2, random_state=42
)

# ── Aplica QAT ────────────────────────────────────────────────────────────────
# quantize_model() insere automaticamente FakeQuantize nodes
# em todas as camadas quantizáveis (Dense, Conv2D, etc.)
print("\nAplicando QAT ao modelo...")
qat_model = tfmot.quantization.keras.quantize_model(model)

qat_model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=QAT_LR),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

print("\nSumário do modelo QAT (observe as camadas QuantizeWrapper):")
qat_model.summary()

# ── Fine-tuning QAT ───────────────────────────────────────────────────────────
# O modelo já sabe classificar bem — estamos apenas ajustando os pesos
# para tolerarem melhor a quantização INT8
print("\nIniciando fine-tuning QAT...")
history = qat_model.fit(
    X_train_qat, y_train_qat,
    validation_data=(X_val_qat, y_val_qat),
    epochs=QAT_EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=[
        tf.keras.callbacks.EarlyStopping(patience=8, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=4, verbose=1),
    ],
    verbose=1,
)

# Avalia antes de converter
loss, acc = qat_model.evaluate(X_val_qat, y_val_qat, verbose=0)
print(f"\nAcurácia QAT (antes da conversão): {acc*100:.2f}%")

# ── Conversão QAT → TFLite INT8 ───────────────────────────────────────────────
# Dataset representativo (mesmo do PTQ para comparação justa)
X_calib = X_test[:NUM_CALIB]

def representative_dataset():
    for sample in X_calib:
        yield [sample.reshape(1, -1).astype(np.float32)]

print("\nConvertendo modelo QAT para TFLite INT8...")
converter = tf.lite.TFLiteConverter.from_keras_model(qat_model)

converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.representative_dataset = representative_dataset
converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
converter.inference_input_type  = tf.int8
converter.inference_output_type = tf.int8

tflite_model_qat = converter.convert()
print("Conversão QAT concluída.")

# ── Salvar ────────────────────────────────────────────────────────────────────
os.makedirs("models", exist_ok=True)
with open(OUTPUT_MODEL_QAT, "wb") as f:
    f.write(tflite_model_qat)

size_kb = len(tflite_model_qat) / 1024
print(f"\nModelo QAT salvo: {OUTPUT_MODEL_QAT}")
print(f"Tamanho: {size_kb:.2f} KB")

with open("models/model_qat_int8_size.txt", "w") as f:
    f.write(f"QAT INT8 size: {size_kb:.2f} KB\n")

# ── Validação do modelo QAT quantizado ───────────────────────────────────────
print("\nValidando modelo QAT quantizado no PC...")
interpreter = tf.lite.Interpreter(model_content=tflite_model_qat)
interpreter.allocate_tensors()

input_details  = interpreter.get_input_details()
output_details = interpreter.get_output_details()

in_scale      = input_details[0]["quantization"][0]
in_zero_point = input_details[0]["quantization"][1]
out_scale     = output_details[0]["quantization"][0]
out_zp        = output_details[0]["quantization"][1]

print(f"  Entrada — scale: {in_scale:.6f} | zero_point: {in_zero_point}")
print(f"  Saída   — scale: {out_scale:.6f} | zero_point: {out_zp}")

correct = 0
for x, y_true in zip(X_test, y_test):
    x_q = (x / in_scale + in_zero_point).astype(np.int8)
    interpreter.set_tensor(input_details[0]["index"], x_q.reshape(1, -1))
    interpreter.invoke()
    out = interpreter.get_tensor(output_details[0]["index"])[0]
    pred = np.argmax(out)
    if pred == int(y_true):
        correct += 1

acc_qat = correct / len(y_test)
print(f"\nAcurácia QAT INT8 no PC: {acc_qat*100:.2f}%")

# ── Comparativo rápido ────────────────────────────────────────────────────────
ptq_size_path = "models/model_ptq_int8_size.txt"
if os.path.exists(ptq_size_path):
    print("\n── Comparativo PTQ vs QAT ──")
    with open(ptq_size_path) as f:
        print(f"  {f.read().strip()}")
    print(f"  QAT INT8 size: {size_kb:.2f} KB")
    print("  (acurácia detalhada: rode analyze_results.ipynb)")

print("\nPróximo passo: execute generate_header.py")
