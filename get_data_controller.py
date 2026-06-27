# Controlador de Recolección de Datos (Conditional Imitation Learning)
# Modo: Conducción Manual + Captura de Imágenes + Guardado en CSV

from controller import Keyboard, Camera
from vehicle import Driver
import numpy as np
import cv2
import os
import csv
from datetime import datetime

# --- CONFIGURACIÓN DEL DATASET ---
DATASET_DIR = "dataset"
IMG_DIR = os.path.join(DATASET_DIR, "images")
CSV_PATH = os.path.join(DATASET_DIR, "driving_log.csv")

# Crear directorios si no existen
os.makedirs(IMG_DIR, exist_ok=True)

# --- CONSTANTES FÍSICAS Y DE CAPTURA ---
MAX_STEERING = 0.6
STEERING_STEP = 0.01
MAX_SPEED_KMH = 15.0
SPEED_STEP = 1.0
CAPTURE_INTERVAL_MS = 120

def get_bgr_image(camera):
    """Extrae la imagen de Webots y le quita el canal Alpha para ahorrar espacio."""
    raw_image = camera.getImage()
    bgra = np.frombuffer(raw_image, np.uint8).reshape(
        (camera.getHeight(), camera.getWidth(), 4)
    )
    return cv2.cvtColor(bgra, cv2.COLOR_BGRA2BGR)

def main():
    driver = Driver()
    timestep = int(driver.getBasicTimeStep())

    # Habilitar cámara
    camera = driver.getDevice("camera")
    camera.enable(timestep)

    # Habilitar teclado
    keyboard = Keyboard()
    keyboard.enable(timestep)

    # Variables de estado
    speed = 0.0
    steering = 0.0
    nav_command = 0 # 0: Recto, 1: Izquierda, 2: Derecha
    img_counter = 0
    # Cuenta los archivos existentes para continuar la numeración
    img_counter = len([name for name in os.listdir(IMG_DIR) if os.path.isfile(os.path.join(IMG_DIR, name))])
    
    # Captura la hora al iniciar el controlador en formato HHMM (ej. 1850)

    session_time = datetime.now().strftime("%H%M")
    driver.setCruisingSpeed(speed)
    last_capture_time = driver.getTime()

    print("--- INICIANDO RECOLECCIÓN DE DATOS ---")
    print("Controles de Conducción:")
    print("  [Arriba/Abajo]    : Acelerar / Frenar")
    print("  [Izquierda/Der]   : Girar volante")
    print("Controles de Comandos de Navegación (CIL):")
    print("  [J] : Siguiente intersección IZQUIERDA")
    print("  [K] : Siguiente intersección RECTO")
    print("  [L] : Siguiente intersección DERECHA")

    # Abrir CSV en modo append (por si detienes y reinicias la simulación)
    file_exists = os.path.isfile(CSV_PATH)
    with open(CSV_PATH, 'a', newline='') as csvfile:
        writer = csv.writer(csvfile)
        # Escribir encabezados solo si el archivo es nuevo
        if not file_exists:
            writer.writerow(['image_path', 'steering_angle', 'nav_command'])

        while driver.step() != -1:
            key = keyboard.getKey()
            steer_active = False

            # Procesar múltiples teclas presionadas
            while key != -1:
                # Control de dirección
                if key == Keyboard.LEFT: #RIGHT:
                    steering = max(steering - STEERING_STEP, -MAX_STEERING)
                    steer_active = True
                elif key == Keyboard.RIGHT:  #LEFT:
                    steering = min(steering + STEERING_STEP, MAX_STEERING)
                    steer_active = True
                
                # Control de velocidad
                elif key == Keyboard.UP:
                    speed = min(speed + SPEED_STEP, MAX_SPEED_KMH)
                elif key == Keyboard.DOWN:
                    speed = max(speed - SPEED_STEP, 0.0)

                # Comandos CIL
                elif key == ord('J'):
                    nav_command = 1
                    print("Comando CIL Actualizado: [1] IZQUIERDA")
                elif key == ord('K'):
                    nav_command = 0
                    print("Comando CIL Actualizado: [0] RECTO")
                elif key == ord('L'):
                    nav_command = 2
                    print("Comando CIL Actualizado: [2] DERECHA")
                
                key = keyboard.getKey()

            # Auto-centrado del volante para simular conducción real
            if not steer_active:
                steering *= 0.95 # Decaimiento progresivo
                if abs(steering) < 0.01:
                    steering = 0.0

            driver.setCruisingSpeed(speed)
            driver.setSteeringAngle(steering)

            # Lógica de Captura Periódica
            current_time = driver.getTime()
            dt_ms = (current_time - last_capture_time) * 1000

            # Solo capturar si el vehículo se está moviendo (para evitar miles de fotos iguales al estar detenido)
            if dt_ms >= CAPTURE_INTERVAL_MS and speed > 0.5:
                # 1. Obtener imagen
                image_bgr = get_bgr_image(camera)
                
                # 2. Generar nombre y ruta
                # Usamos zfill para que los nombres queden ordenados: img_000001.jpg 
                filename = f"img_{session_time}_{str(img_counter).zfill(6)}.jpg"
                img_path = os.path.join(IMG_DIR, filename)
                
                # 3. Guardar en disco local
                cv2.imwrite(img_path, image_bgr)
                
                # 4. Registrar en CSV
                # Nota: guardamos la ruta relativa para evitar problemas al subir a Github/Colab
                relative_path = f"images/{filename}"
                writer.writerow([relative_path, round(steering, 4), nav_command])
                
                # --- AGREGA ESTA LÍNEA ---
                csvfile.flush() # Fuerza a Windows/Mac a guardar los datos en el disco al instante
                img_counter += 1
                last_capture_time = current_time

if __name__ == "__main__":
    main()