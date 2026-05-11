"""
convert_ptq.py
==============
Converte o modelo float32 treinado para INT8 via PTQ
(Post-Training Quantization).

O dataset representativo calibra os ranges de quantização
das ativações — use sempre amostras reais do conjunto de treino.

Entrada:  models/model_float32.keras
          models/X_test.npy  (usado como dataset representativo)
          models/scaler.pkl

Saída:    models/model_ptq_int8.tflite
          models/model_ptq_int8_size.txt
"""

import os
os.environ["TF_USE_LEGACY_KERAS"] = "1"
import numpy as np
import tensorflow as tf
import pickle

INPUT_MODEL  = "models/model_float32.keras"
OUTPUT_MODEL = "models/model_ptq_int8.tflite"
X_TEST_PATH  = "models/X_test.npy"
SCALER_PATH  = "models/scaler.pkl"
NUM_CALIB    = 200   # amostras para calibração (100–500 é suficiente)

# ── Carrega modelo e dados ────────────────────────────────────────────────────
print("Carregando modelo float32...")
model = tf.keras.models.load_model(INPUT_MODEL)
model.summary()

print("Carregando dados de calibração...")
X_calib = np.load(X_TEST_PATH)[:NUM_CALIB]
print(f"  {len(X_calib)} amostras para calibração")

# ── Dataset representativo ────────────────────────────────────────────────────
# O TFLite usa essas amostras para estimar os min/max de cada ativação
# e definir os parâmetros de quantização (scale e zero_point).
# Quanto mais representativas as amostras, menor a degradação de acurácia.
def representative_dataset():
    for sample in X_calib:
        # Shape esperado: (1, num_features) — float32
        yield [sample.reshape(1, -1).astype(np.float32)]

# ── Conversão PTQ INT8 ────────────────────────────────────────────────────────
print("\nIniciando conversão PTQ INT8...")
converter = tf.lite.TFLiteConverter.from_keras_model(model)

# Habilita otimização padrão (quantização de pesos e ativações)
converter.optimizations = [tf.lite.Optimize.DEFAULT]

# Dataset de calibração para quantização das ativações
converter.representative_dataset = representative_dataset

# Força INT8 completo — pesos E ativações em INT8
# Sem isso, o TFLite quantiza só os pesos e mantém ativações em float (modo híbrido)
converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]

# Entrada e saída do modelo também em INT8
# Importante para o firmware: simplifica a conversão de dados no MCU
converter.inference_input_type  = tf.int8
converter.inference_output_type = tf.int8

tflite_model = converter.convert()
print("Conversão PTQ concluída.")

# ── Salvar ────────────────────────────────────────────────────────────────────
os.makedirs("models", exist_ok=True)
with open(OUTPUT_MODEL, "wb") as f:
    f.write(tflite_model)

size_kb = len(tflite_model) / 1024
print(f"\nModelo PTQ salvo: {OUTPUT_MODEL}")
print(f"Tamanho: {size_kb:.2f} KB")

with open("models/model_ptq_int8_size.txt", "w") as f:
    f.write(f"PTQ INT8 size: {size_kb:.2f} KB\n")

# ── Validação rápida ──────────────────────────────────────────────────────────
print("\nValidando modelo quantizado no PC...")
y_test = np.load("models/y_test.npy")
X_test = np.load(X_TEST_PATH)

interpreter = tf.lite.Interpreter(model_content=tflite_model)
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

acc = correct / len(y_test)
print(f"\nAcurácia PTQ INT8 no PC: {acc*100:.2f}%")
print("Compare com a acurácia do modelo float32 para estimar a degradação.")
print("\nPróximo passo: execute convert_qat.py")
