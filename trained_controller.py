from vehicle import Driver
from controller import Keyboard, Camera, DistanceSensor
import numpy as np
import cv2
import tensorflow as tf
import os

# --- CONFIGURACIÓN ---
MODEL_PATH = 'modelo_autonomo_cil.h5'
MAX_SPEED_KMH = 12.0 # Velocidad prudente para pruebas
RADAR_THRESHOLD = 5.0 # Distancia en metros para frenar de emergencia

def get_bgr_image(camera):
    """Extrae la imagen de Webots (BGRA) y la convierte a BGR."""
    raw_image = camera.getImage()
    bgra = np.frombuffer(raw_image, np.uint8).reshape(
        (camera.getHeight(), camera.getWidth(), 4)
    )
    return cv2.cvtColor(bgra, cv2.COLOR_BGRA2BGR)

@tf.keras.utils.register_keras_serializable()
def select_branch(args):
    branches, cmd = args
    out_0, out_1, out_2 = branches

    sel_0 = out_0 * tf.expand_dims(cmd[:, 0], -1)
    sel_1 = out_1 * tf.expand_dims(cmd[:, 1], -1)
    sel_2 = out_2 * tf.expand_dims(cmd[:, 2], -1)

    return sel_0 + sel_1 + sel_2

def main():
    driver = Driver()
    timestep = int(driver.getBasicTimeStep())

    # 1. Cargar el Modelo Entrenado
    print(f"Cargando modelo desde {MODEL_PATH}...")
    #model = tf.keras.models.load_model(MODEL_PATH)

   

    model = tf.keras.models.load_model(
        MODEL_PATH,
        custom_objects={"select_branch": select_branch},
        compile=False,
        safe_mode=False
    )

    print("Modelo cargado exitosamente.")

    # 2. Inicializar Sensores
    camera = driver.getDevice("camera")
    camera.enable(timestep)

    # Sensor de distancia frontal (Ajusta el nombre según tu nodo en Webots)
    radar = driver.getDevice("distance sensor") 
    if radar:
        radar.enable(timestep)

    keyboard = Keyboard()
    keyboard.enable(timestep)

    # Variables de estado inicial
    nav_command = 0 # Inicia yendo recto
    driver.setCruisingSpeed(MAX_SPEED_KMH)

    print("--- INICIANDO CONDUCCIÓN AUTÓNOMA CIL ---")
    print("  [J] : Siguiente intersección IZQUIERDA")
    print("  [K] : Siguiente intersección RECTO")
    print("  [L] : Siguiente intersección DERECHA")

    # Bucle principal de simulación
    while driver.step() != -1:
        # 3. Leer Comando del Usuario
        key = keyboard.getKey()
        if key == ord('J'):
            nav_command = 1
            print("CIL -> Preparando giro a la IZQUIERDA")
        elif key == ord('K'):
            nav_command = 0
            print("CIL -> Manteniendo RECTO")
        elif key == ord('L'):
            nav_command = 2
            print("CIL -> Preparando giro a la DERECHA")

        # 4. Procesar la Visión
        image_bgr = get_bgr_image(camera)
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        
        # Redimensionar al tamaño que espera la red neuronal
        image_resized = cv2.resize(image_rgb, (200, 66))
        
        # Normalizar y expandir dimensiones para crear el "batch" de 1 imagen
        img_array = (image_resized / 255.0).astype(np.float32)
        img_array = np.expand_dims(img_array, axis=0)

        # Preparar el comando (One-Hot Encoding manual)
        cmd_array = np.zeros((1, 3), dtype=np.float32)
        cmd_array[0, nav_command] = 1.0

        # 5. Inferencia (Predicción del Ángulo)
        prediction = model.predict([img_array, cmd_array], verbose=0)
        steering_angle = float(prediction[0][0])
        
        print(f"Comando: {nav_command} | Steering predicho: {steering_angle:.4f}")
        # 6. Freno de Emergencia (Obstáculos)
        current_speed = MAX_SPEED_KMH
        if radar:
            dist = radar.getValue()
            #print("distancia  -  ",dist)
            if dist < RADAR_THRESHOLD:
                current_speed = 0.0 # Frenar por completo
                print(f"¡OBSTÁCULO DETECTADO A {round(dist, 2)}m! Frenando.")

        # 7. Actuar sobre el vehículo
        driver.setSteeringAngle(steering_angle)
        driver.setCruisingSpeed(current_speed)

if __name__ == "__main__":
    main()