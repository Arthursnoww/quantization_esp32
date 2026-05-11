"""
generate_header.py
==================
Converte os arquivos .tflite em arrays C (.h) prontos para incluir
no firmware do ESP32 ou RP2040 com TFLite Micro.

Também imprime os parâmetros de quantização (scale e zero_point)
de entrada e saída — necessários para converter float↔int8 no MCU.

Entrada:  models/model_ptq_int8.tflite
          models/model_qat_int8.tflite

Saída:    ../firmware/esp32_inference/model_ptq.h
          ../firmware/esp32_inference/model_qat.h
          ../firmware/rp2040_inference/model_ptq.h
          ../firmware/rp2040_inference/model_qat.h
"""

import os
os.environ["TF_USE_LEGACY_KERAS"] = "1"
import struct
import tensorflow as tf

MODELS = {
    "ptq": "models/model_ptq_int8.tflite",
    "qat": "models/model_qat_int8.tflite",
}

FIRMWARE_DIRS = [
    "../firmware/esp32_inference",
    "../firmware/rp2040_inference",
]

def tflite_to_c_header(tflite_path: str, var_name: str) -> str:
    """
    Converte um arquivo .tflite em um header C com array de bytes.
    Formato compatível com TFLite Micro (PROGMEM para ESP32/Arduino).
    """
    with open(tflite_path, "rb") as f:
        data = f.read()

    lines = [
        f"// Gerado automaticamente por generate_header.py",
        f"// Fonte: {tflite_path}",
        f"// Tamanho: {len(data)} bytes ({len(data)/1024:.2f} KB)",
        f"",
        f"#pragma once",
        f"#include <stdint.h>",
        f"",
        f"// O atributo ALIGN(8) garante que o modelo esteja",
        f"// alinhado na memória — exigido pelo TFLite Micro.",
        f"alignas(8) const uint8_t {var_name}[] = {{",
    ]

    # Formata os bytes em linhas de 12 valores
    hex_values = [f"0x{b:02x}" for b in data]
    chunk_size = 12
    for i in range(0, len(hex_values), chunk_size):
        chunk = hex_values[i:i + chunk_size]
        lines.append("  " + ", ".join(chunk) + ",")

    lines += [
        "};",
        f"",
        f"const int {var_name}_len = {len(data)};",
        f"",
    ]
    return "\n".join(lines)


def print_quantization_params(tflite_path: str, label: str):
    """
    Imprime scale e zero_point de entrada e saída.
    Esses valores são necessários no firmware para converter float↔int8.
    """
    interpreter = tf.lite.Interpreter(model_path=tflite_path)
    interpreter.allocate_tensors()

    inp = interpreter.get_input_details()[0]
    out = interpreter.get_output_details()[0]

    in_scale, in_zp   = inp["quantization"]
    out_scale, out_zp = out["quantization"]

    print(f"\n── Parâmetros de quantização [{label}] ──────────────────────")
    print(f"  Input  dtype: {inp['dtype'].__name__}  shape: {inp['shape'].tolist()}")
    print(f"  Input  scale: {in_scale:.8f}  zero_point: {in_zp}")
    print(f"  Output dtype: {out['dtype'].__name__}  shape: {out['shape'].tolist()}")
    print(f"  Output scale: {out_scale:.8f}  zero_point: {out_zp}")
    print(f"")
    print(f"  No firmware (C++), use:")
    print(f"    // float → int8")
    print(f"    input->data.int8[i] = (int8_t)(valor_float / {in_scale:.6f}f + {in_zp});")
    print(f"    // int8 → float (para a saída)")
    print(f"    float prob = (output->data.int8[i] - {out_zp}) * {out_scale:.6f}f;")


# ── Geração dos headers ───────────────────────────────────────────────────────
for firmware_dir in FIRMWARE_DIRS:
    os.makedirs(firmware_dir, exist_ok=True)

for key, tflite_path in MODELS.items():
    if not os.path.exists(tflite_path):
        print(f"[AVISO] Arquivo não encontrado: {tflite_path} — pulando.")
        continue

    var_name = f"g_model_{key}"
    header   = tflite_to_c_header(tflite_path, var_name)
    filename = f"model_{key}.h"

    for firmware_dir in FIRMWARE_DIRS:
        out_path = os.path.join(firmware_dir, filename)
        with open(out_path, "w") as f:
            f.write(header)
        size_kb = os.path.getsize(tflite_path) / 1024
        print(f"Gerado: {out_path}  ({size_kb:.2f} KB)")

    print_quantization_params(tflite_path, key.upper())

print("\nHeaders gerados com sucesso!")
print("Inclua model_ptq.h ou model_qat.h no seu sketch Arduino:")
print('  #include "model_ptq.h"  // ou model_qat.h')
print('  // Use g_model_ptq e g_model_ptq_len no interpretador')
