import tensorflow as tf
import matplotlib.pyplot as plt
import warnings
from tensorflow.keras import layers
from tensorflow.keras.models import Sequential
from tensorflow.keras.models import load_model
import numpy as np
import os
import time
from IPython.display import clear_output
from IPython.display import Image as IImage
IImage("panda-cat.gif")
from tqdm.auto import tqdm, trange
import keras_cv
from tensorflow import keras
from PIL import Image

warnings.filterwarnings("ignore")

(train_images, train_labels), _ = tf.keras.datasets.fashion_mnist.load_data()

train_images = train_images.reshape(train_images.shape[0], 28, 28, 1).astype('float32')
train_images = (train_images - 127.5) / 127.5
batch_size = 256

train_ds = tf.data.Dataset.from_tensor_slices(train_images).shuffle(60000).batch(batch_size)

num_images_to_show = 10
plt.figure(figsize = (10,10))

for i in range(num_images_to_show):
    plt.subplot(1, num_images_to_show, i+1)
    plt.imshow(train_images[i].reshape(28, 28), cmap='gray')
    plt.axis('off')
plt.show()

def constroi_gerador():
    model = Sequential()
    model.add(layers.Input(shape=(100,)))
    model.add(layers.Dense(7*7*256, use_bias=False))
    model.add(layers.BatchNormalization())
    model.add(layers.LeakyReLU())
    model.add(layers.Reshape((7, 7, 256)))
    model.add(layers.Conv2DTranspose(128, (5,5), strides=(1, 1), padding='same', use_bias=False))
    model.add(layers.BatchNormalization())
    model.add(layers.LeakyReLU())
    model.add(layers.Conv2DTranspose(64, (5, 5), strides=(2, 2), padding='same', use_bias=False))
    model.add(layers.BatchNormalization())
    model.add(layers.LeakyReLU())
    model.add(layers.Conv2DTranspose(1, (5, 5), strides=(2, 2), padding='same', use_bias=False, activation='tanh'))
    return model

gerador = constroi_gerador()

dimensao_ruido = 100
ruido = tf.random.normal([1, dimensao_ruido])

imagem_gerada = gerador(ruido, training=False)
plt.imshow((imagem_gerada[0] * 127.5 + 127.5).numpy())
plt.axis('off')
plt.show()


def constroi_discriminador():
    model = Sequential()

    model.add(layers.Input(shape=(28, 28, 1)))
    model.add(layers.Conv2D(64,(5,5), strides = (2,2), padding='same'))
    model.add(layers.LeakyReLU())
    model.add(layers.Dropout(0.3))

    model.add(layers.Conv2D(128, (5, 5), strides=(2, 2), padding='same'))
    model.add(layers.LeakyReLU())
    model.add(layers.Dropout(0.3))

    model.add(layers.Flatten())
    model.add(layers.Dense(1))

    return model

discriminador = constroi_discriminador()

decisao = discriminador(imagem_gerada)

print(decisao)

cross_entropy = tf.keras.losses.BinaryCrossentropy(from_logits=True)

def custo_descriminador(real_output, fake_output):
    real_loss = cross_entropy(tf.ones_like(real_output), real_output)
    fake_loss = cross_entropy(tf.zeros_like(fake_output), fake_output)
    total_loss = real_loss + fake_loss
    return total_loss


def custo_gerador(fake_output):
    return cross_entropy(tf.ones_like(fake_output), fake_output)

otimizador_gerador = tf.keras.optimizers.Adam(1e-4)
otimizador_discriminador = tf.keras.optimizers.Adam(1e-4)

checkpoint_dir = './training_checkpoints'
checkpoint_prefix = os.path.join(checkpoint_dir, 'ckpt')
checkpoint = tf.train.Checkpoint(generator_optimizer= otimizador_gerador,
                                 discriminator_optimizer= otimizador_discriminador,
                                 generator = gerador,
                                 discriminator = discriminador)

epocas = 5
dimensao_ruido = 100
numero_exemplos_treinamento = 16

seed = tf.random.normal([numero_exemplos_treinamento, dimensao_ruido])

@tf.function
def passo_treino(images):
    ruido = tf.random.normal([batch_size, dimensao_ruido])

    with tf.GradientTape() as gen_tape, tf.GradientTape() as disc_tape:
        generated_images = gerador(ruido, training = True)

        real_output = discriminador(images, training = True)
        fake_output = discriminador(generated_images, training = True)

        gen_loss = custo_gerador(fake_output)
        disc_loss = custo_descriminador(real_output, fake_output)

        gradients_of_generator = gen_tape.gradient(gen_loss, gerador.trainable_variables)
        gradients_of_desgenerator = disc_tape.gradient(disc_loss, discriminador.trainable_variables)

        otimizador_gerador.apply_gradients(zip(gradients_of_generator, gerador.trainable_variables))
        otimizador_discriminador.apply_gradients(zip(gradients_of_desgenerator, discriminador.trainable_variables))

def treino(dataset, epocas):
    for epoca in range(epocas):
        start = time.time()

        for image_batch in dataset:
            passo_treino(image_batch)

        clear_output(wait = True)
        gera_e_salva_imagens(gerador, epoca + 1, seed)
        if(epoca + 1) % 15 == 0:
            checkpoint.save(file_prefix = checkpoint_prefix)

        print(f'Tempo por epoca {epoca + 1} é {time.time() - start}')

        clear_output(wait = True)

        gera_e_salva_imagens(gerador, epoca +1, seed)

def gera_e_salva_imagens(modelo, epoca, entrada):

    previsao = modelo(entrada, training = False)

    fig = plt.figure(figsize = (4,4))

    for i in range(previsao.shape[0]):
        plt.subplot(4,4, i + 1)
        plt.imshow(previsao[i, : , : , 0] * 127.5 + 127.5, cmap = 'gray')
        plt.axis('off')

    plt.savefig('image_at_epoch_{:04d}.png'.format(epoca))
    plt.show()


treino(train_ds, epocas)

# checkpoint.restore(tf.train.latest_checkpoint(checkpoint_dir))

gerador.save('modelo_gerador.keras')

gerador_carregado = load_model('modelo_gerador.keras')

new_noise = tf.random.normal([1, dimensao_ruido])

new_generated_image = gerador_carregado(new_noise, training = False)

plt.imshow((new_generated_image[0] * 127.5 + 127.5).numpy())
plt.axis('off')
plt.show()


(X_treino, y_treino), (X_teste, y_teste) = tf.keras.datasets.fashion_mnist.load_data()

X_treino = (X_treino / 127.5) - 1
X_treino = np.expand_dims(X_treino, axis = -1)

IMG_SIZE = 28
BATCH_SIZE = 128
timesteps = 16
time_bar = 1 - np.linspace(0,1, timesteps + 1)

def cvtImg(img):
    img = img - img.min()
    img = (img / img.max())
    return img.astype(np.float32)


def show_examples(x):
    num_images = x.shape[0]
    plt.figure(figsize = (10,10))
    for i in range(min(25, num_images)):
        plt.subplot(5,5, i + 1)
        img = cvtImg(x[i])
        plt.imshow(img.squeeze(), cmap = 'gray')
        plt.axis('off')

show_examples(X_treino)

def forward_noise(x, t):
    a = time_bar[t]      # imagem no tempo t
    b = time_bar[t + 1]  # imagem em t + 1
    
    ruido = np.random.normal(size=x.shape)  # Gera máscara de ruído
    a = a.reshape((-1, 1, 1, 1))
    b = b.reshape((-1, 1, 1, 1))
    img_a = x * (1 - a) + ruido * a
    img_b = x * (1 - b) + ruido * b
    
    return img_a, img_b

def generate_ts(num):
    return np.random.randint(0, timesteps, size=num)

t = generate_ts(3)
a,b = forward_noise(X_treino[:3], t)
show_examples(a)

def block(x):
    x = layers.Conv2D(128, kernel_size=3, padding='same')(x)
    x = layers.LayerNormalization()(x)
    x = layers.Activation('relu')(x)
    return x

x_input = layers.Input(shape=(28, 28, 1), name='x_input')

def make_model():
    x = x_input = layers.Input(shape=(28, 28, 1), name='x_input')
    
    x_ts = x_ts_input = layers.Input(shape=(1,), name='x_ts_input')
    x_ts = layers.Dense(192)(x_ts)
    x_ts = layers.LayerNormalization()(x_ts)
    x_ts = layers.Activation('relu')(x_ts)

    x = x28 = block(x)
    x = layers.MaxPool2D(2, padding = 'same')(x)

    x = x14 = block(x)
    x = layers.MaxPool2D(2, padding = 'same')(x)

    x = x7 = block(x)
    x = layers.MaxPool2D(2, padding = 'same')(x)

    x = x4 = block(x)

    x = layers.Flatten()(x)
    x = layers.Concatenate()([x, x_ts])
    x = layers.Dense(128)(x)
    x = layers.LayerNormalization()(x)
    x = layers.Activation('relu')(x)

    x = layers.Dense(4 * 4 * 32)(x)
    x = layers.LayerNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.Reshape((4, 4, 32))(x)
    
    x = layers.Concatenate()([x, x4])
    x = block(x)
    x = layers.Conv2DTranspose(128, kernel_size=3, strides=2, padding='same')(x)
    x = layers.Cropping2D(((0, 1), (0, 1)))(x)

    x = layers.Concatenate()([x, x7])
    x = block(x)
    x = layers.Conv2DTranspose(128, kernel_size=3, strides=2, padding='same')(x)  # 7x7 -> 14x14
    
    x = layers.Concatenate()([x, x14])
    x = block(x)
    x = layers.Conv2DTranspose(128, kernel_size=3, strides=2, padding='same')(x)  # 14x14 -> 28x28
    
    x = layers.Concatenate()([x, x28])
    x = block(x)

    x = layers.Conv2D(1, kernel_size=1, padding='same')(x)

    model = tf.keras.models.Model([x_input, x_ts_input], x)

    return model

model = make_model()

model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate = 0.0008), loss=tf.keras.losses.MeanAbsoluteError())

def predict(model, timesteps = 50, batch_size = 32):
    # Inicialize com ruído gaussiano
    x = np.random.normal(size=(batch_size, 28, 28, 1))

    for i in trange(timesteps):
        t = np.full((batch_size, 1), i)  # Tempo como um vetor coluna
        x = model.predict([x, t], verbose = 0)

    # Normalize as imagens para o intervalo [0, 1]
    x = (x - x.min()) / (x.max() - x.min())

    show_examples(x)

predict(model)

def predict_step(model, timesteps = 50, num_samples = 8):
    xs = []
    x = np.random.normal(size=(num_samples, 28, 28, 1))  # Ajustado para Fashion MNIST

    for i in trange(timesteps):
        t = np.full((num_samples, 1), i)  # Tempo como vetor coluna
        x = model.predict([x, t], verbose = 0)
        if i % 5 == 0:  # Salva a cada 5 passos para reduzir o número de imagens
            xs.append(x[0])

    # Normaliza as imagens para o intervalo [0, 1]
    xs = [(x - x.min()) / (x.max() - x.min()) for x in xs]

    plt.figure(figsize=(20, 3))
    for i, img in enumerate(xs):
        plt.subplot(1, len(xs), i+1)
        plt.imshow(cvtImg(img), cmap='gray')
        plt.title(f'Step {i*5}')
        plt.axis('off')
    plt.tight_layout()
    plt.show()

predict_step(model)

def train_one(x_img):
    x_ts = generate_ts(len(x_img))
    x_a, x_b = forward_noise(x_img, x_ts)
    loss = model.train_on_batch([x_a, x_ts], x_b)
    return loss


def train(R = 1):
    bar = trange(R)
    total = 100
    for i in bar:
        for j in range(total):
            x_img = X_treino[np.random.randint(len(X_treino), size = BATCH_SIZE)]
            loss = train_one(x_img)
            pg = (j / total) * 100
            if j % 5 == 0:
                bar.set_description(f'loss : {loss:.5f}, p : {pg:.2f}%')


train()

predict(model)

predict_step(model)

keras.mixed_precision.set_global_policy("mixed_float16")

modelo = keras_cv.models.StableDiffusion(img_width = 512, img_height = 512, jit_compile = True)

imagens = modelo.text_to_image("A beautiful landscape with mountains and a river", batch_size = 3)

def plot_images(imagens):
    plt.figure(figsize = (20, 20))
    for i in range(len(imagens)):
        ax = plt.subplot(1, len(imagens), i + 1)
        plt.imshow(imagens[i])
        plt.axis('off')
    plt.show()


plot_images(imagens)
prompt_1 = "Panda wearing a blue hat, dark fantasy art, "
prompt_2 = "Cat wearing a blue hat, dark fantasy art, "
interpolation_steps = 5

encoding_1 = tf.squeeze(model.encode_text(prompt_1))
encoding_2 = tf.squeeze(model.encode_text(prompt_2))

interpolated_encodings = tf.linspace(encoding_1, encoding_2, interpolation_steps)

seed = 12345
noise = tf.random.normal((512 // 8 , 512 // 8 , 4), seed = seed)


images = model.generate_images(interpolated_encodings, batch_size = interpolation_steps, diffusion_noise = noise)

def export_as_gif(filename, images, frames_per_second=10, rubber_band=False):
    if rubber_band:
        images += images[2:-1][::-1]
    images[0].save(
        filename,
        save_all=True,
        append_images=images[1:],
        duration=1000 // frames_per_second,
        loop=0,
    )

export_as_gif(
    "panda-cat.gif",
    [Image.fromarray(img) for img in images],
    frames_per_second=2,
    rubber_band=True,
)

IImage('panda-cat.gif')

interpolation_steps = 150
batch_size = 3
batches = interpolation_steps // batch_size

interpolated_encodings = tf.linspace(encoding_1, encoding_2, interpolation_steps)

batched_encodings = tf.split(interpolated_encodings, batches)

images = []

for batch in range(batches):
    images += [
        Image.fromarray(img)
        for img in model.generate_image(
            batched_encodings[batch],
            batch_size=batch_size,
            num_steps=25,
            diffusion_noise=noise,
        )
    ]

export_as_gif("panda-cat-fino.gif", images, rubber_band=True)
