import math
import numpy as np
# as bibliotecas math e numpy serão usadas para gerar os dados de treino e teste, isto é, usadas para gerar os valores de seno
import tensorflow as tf
from tensorflow.keras import layers
from everywhereml.code_generators.tensorflow import tf_porter

# a variável SAMPLES recebe a quantidade de dados que vamos gerar para x e y, ou seja, um valor entre 0 e pi e o respectivo seno desse valor
SAMPLES = 1000
# aqui, usaremos uma função do numpy para gerar uma quantidade números aleatórios entre um intervalo, definido entre 0 e 2*pi 
x_values = np.random.uniform(low=0, high=2*math.pi, size=SAMPLES)
# e então, geramos os dados de seno correspondentes, através da função sin do numpy
y_values = np.sin(x_values)

def get_model():
    # a variável SAMPLES recebe a quantidade de dados que vamos gerar para x e y, ou seja, um valor entre 0 e pi e o respectivo seno desse valor
    SAMPLES = 1000
    # a função seed, do numpy, define uma "semente" para gerar números aleatórios, garantindo que a sequência permaneça a mesma em várias execuções, permitindo reprodutibilidade
    np.random.seed(1337)
    # aqui, usaremos uma função do numpy para gerar uma quantidade números aleatórios entre um intervalo, definido entre 0 e 2*pi 
    x_values = np.random.uniform(low=0, high=2*math.pi, size=SAMPLES)
    # agora, usaremos outra função do numpy para embaralhar os dados gerados
    np.random.shuffle(x_values)
    # e então, geramos os dados de seno correspondentes, através da função sin do numpy
    y_values = np.sin(x_values)
    # o próximo passo é adicionar algum tipo de ruído aos dados. A função randn do numpy gera dados aleatórios pertencentes à distribuição normal, a partir de um formato especificado
    y_values += 0.1 * np.random.randn(*y_values.shape)

    # agora, com os dados em mãos, podemos separá-los entre treino e teste.
    TRAIN_SPLIT =  int(0.6 * SAMPLES)
    TEST_SPLIT = int(0.2 * SAMPLES + TRAIN_SPLIT)
    x_train, x_test, x_validate = np.split(x_values, [TRAIN_SPLIT, TEST_SPLIT])
    y_train, y_test, y_validate = np.split(y_values, [TRAIN_SPLIT, TEST_SPLIT])

    # aqui, criaremos uma rede neural com 2 camadas de 16 neurônios
    model = tf.keras.Sequential()
    model.add(layers.Dense(16, activation='relu', input_shape=(1,)))
    model.add(layers.Dense(16, activation='relu'))
    model.add(layers.Dense(1))
    # e então definimos as métricas e o otimizador, que é algoritmo usado para minimizar uma função de perda em relação aos parâmetros treináveis do modelo
    model.compile(optimizer='rmsprop', loss='mse', metrics=['mae'])
    # finalmente, treinamos o modelo
    model.fit(x_train, y_train, epochs=200, batch_size=16,
                        validation_data=(x_validate, y_validate))
    # precisamos que, além do próprio modelo, a função retorne os dados de treino para que possam ser usados pela biblioteca everywhereml
    return model, x_train, y_train

 # chamamos a função para treinar o modelo
tf_model, x_train, y_train = get_model()

# e então usamos a função do TensorFlow para converter o modelo para o TensorFlow Lite
converter = tf.lite.TFLiteConverter.from_keras_model(tf_model)
tflite_model = converter.convert()

with open('model.tflite', 'wb') as f:
    f.write(tflite_model)

# agora usamos a biblioteca everywhereml para converter o modelo do TF Lite em um código c++
porter = tf_porter(tflite_model, x_train, y_train)
cpp_code = porter.to_cpp(instance_name='modelo_seno', arena_size=4096)

print(cpp_code)
# salve o código gerado em um arquivo c++