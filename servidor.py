import os
import json
import sqlite3
from datetime import datetime

import cv2
import numpy as np
import chromadb
import paho.mqtt.client as mqtt
import firebase_admin
from firebase_admin import credentials, firestore
from fastapi import FastAPI, File, UploadFile, BackgroundTasks
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from deepface import DeepFace

# --- CONFIGURACIÓN ---
MODELO_EMBEDDING = "Facenet512"
DETECTOR = "opencv"          # Para más robustez prueba "retinaface" o "mtcnn"
UMBRAL_COSENO = 0.35
MQTT_BROKER = "broker.hivemq.com"
MQTT_PORT = 1883
MQTT_TOPIC = "aiot/laboratorio/acceso/puerta1"
CARPETA_CAPTURAS = "capturas"
DB_BITACORA = "bitacora_accesos.db"

os.makedirs(CARPETA_CAPTURAS, exist_ok=True)

app = FastAPI(title="Backend Biométrico AIoT")
app.mount("/capturas", StaticFiles(directory=CARPETA_CAPTURAS), name="capturas")

# 1. Base de datos vectorial (ChromaDB)
chroma_client = chromadb.PersistentClient(path="./db_biometrica")
coleccion = chroma_client.get_or_create_collection(
    name="estudiantes_autorizados",
    metadata={"hnsw:space": "cosine"}
)


# 2. Bitácora relacional (SQLite)
def init_db():
    with sqlite3.connect(DB_BITACORA) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS accesos (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT,
                identidad TEXT,
                distancia REAL,
                estatus TEXT,
                imagen_url TEXT
            )
        """)


def registrar_acceso(identidad: str, distancia: float, estatus: str, imagen_url: str):
    with sqlite3.connect(DB_BITACORA) as conn:
        conn.execute(
            "INSERT INTO accesos (timestamp, identidad, distancia, estatus, imagen_url) "
            "VALUES (?, ?, ?, ?, ?)",
            (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), identidad,
             round(distancia, 4), estatus, imagen_url)
        )


init_db()

# 3. Cliente MQTT persistente
mqtt_client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
mqtt_client.connect(MQTT_BROKER, MQTT_PORT, keepalive=60)
mqtt_client.loop_start()

# 4. Conexión a la nube (Google Firebase Firestore)
try:
    cred = credentials.Certificate("serviceAccountKey.json")
    if not firebase_admin._apps:
        firebase_admin.initialize_app(cred)
    db_cloud = firestore.client()
    print("Conexión con Firebase Firestore establecida.")
except Exception as e:
    db_cloud = None
    print(f"No se pudo conectar a Firebase (operando solo en modo local): {e}")


def publicar_en_firebase(identidad: str, distancia: float, estatus: str):
    """Envía el evento de acceso a Cloud Firestore. Se ejecuta en segundo plano
    para no bloquear la respuesta si falla internet."""
    if db_cloud is None:
        return
    try:
        db_cloud.collection("accesos_remotos").add({
            "identidad": identidad,
            "distancia": round(distancia, 4),
            "estatus": estatus,
            "timestamp": firestore.SERVER_TIMESTAMP,
            "hora_local": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        })
    except Exception as e:
        print(f"Error al sincronizar con la nube: {e}")


# --- ENDPOINTS ---

@app.get("/")
async def ver_dashboard():
    return FileResponse("dashboard.html")


@app.get("/api/accesos")
async def obtener_accesos():
    with sqlite3.connect(DB_BITACORA) as conn:
        conn.row_factory = sqlite3.Row
        filas = conn.execute(
            "SELECT * FROM accesos ORDER BY id DESC LIMIT 20"
        ).fetchall()
    return [dict(fila) for fila in filas]


@app.post("/verificar")
async def verificar_identidad(background_tasks: BackgroundTasks,
                              imagen: UploadFile = File(...)):
    contenido = await imagen.read()
    arr = np.frombuffer(contenido, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)

    if img is None:
        return {"estatus": "error", "mensaje": "Imagen inválida"}

    # Guardar captura para mostrarla en el dashboard
    nombre_archivo = f"cap_{int(datetime.now().timestamp() * 1000)}.jpg"
    ruta_guardado = os.path.join(CARPETA_CAPTURAS, nombre_archivo)
    cv2.imwrite(ruta_guardado, img)
    imagen_url = f"/capturas/{nombre_archivo}"

    # Extraer embedding facial
    try:
        res = DeepFace.represent(
            img_path=img,
            model_name=MODELO_EMBEDDING,
            detector_backend=DETECTOR,
            enforce_detection=True
        )
        vector = np.array(res[0]["embedding"], dtype=np.float32)
        vector = vector / np.linalg.norm(vector)
    except ValueError:
        registrar_acceso("Sin rostro", 1.0, "sin_rostro", imagen_url)
        background_tasks.add_task(publicar_en_firebase, "Sin rostro", 1.0, "sin_rostro")
        return {"estatus": "sin_rostro", "identidad": "N/A", "distancia": 1.0}
    except Exception as e:
        print(f"Error inesperado al procesar la imagen: {e}")
        return {"estatus": "error", "mensaje": "Error interno al procesar la imagen"}

    # Búsqueda vectorial en ChromaDB
    consulta = coleccion.query(query_embeddings=[vector.tolist()], n_results=1)

    if not consulta["ids"] or not consulta["ids"][0]:
        registrar_acceso("BD vacía", 1.0, "denegado", imagen_url)
        background_tasks.add_task(publicar_en_firebase, "BD vacía", 1.0, "denegado")
        return {"estatus": "denegado", "identidad": "BD vacía", "distancia": 1.0}

    identidad = consulta["ids"][0][0]
    distancia = float(consulta["distances"][0][0])

    if distancia <= UMBRAL_COSENO:
        estatus = "autorizado"
    else:
        estatus = "denegado"
        identidad = "Desconocido"

    registrar_acceso(identidad, distancia, estatus, imagen_url)
    background_tasks.add_task(publicar_en_firebase, identidad, distancia, estatus)

    payload = {
        "estatus": estatus,
        "identidad": identidad,
        "distancia": round(distancia, 4)
    }
    mqtt_client.publish(MQTT_TOPIC, json.dumps(payload))

    return payload
