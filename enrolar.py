import os
import numpy as np
import chromadb
from deepface import DeepFace

CARPETA_DATASET = "dataset_autorizados"
MODELO_EMBEDDING = "Facenet512"

def enrolar_estudiantes():
    cliente = chromadb.PersistentClient(path="./db_biometrica")
    coleccion = cliente.get_or_create_collection(
        name="estudiantes_autorizados",
        metadata={"hnsw:space": "cosine"}
    )

    if not os.path.exists(CARPETA_DATASET):
        print(f"Crea la carpeta '{CARPETA_DATASET}' con subcarpetas por estudiante.")
        return

    for estudiante_id in os.listdir(CARPETA_DATASET):
        ruta_est = os.path.join(CARPETA_DATASET, estudiante_id)
        if not os.path.isdir(ruta_est):
            continue

        embeddings = []
        for archivo in os.listdir(ruta_est):
            if not archivo.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            ruta_img = os.path.join(ruta_est, archivo)
            try:
                res = DeepFace.represent(
                    img_path=ruta_img,
                    model_name=MODELO_EMBEDDING,
                    detector_backend="opencv",
                    enforce_detection=True
                )
                embeddings.append(np.array(res[0]["embedding"], dtype=np.float32))
            except Exception as e:
                print(f"⚠️ No se detectó rostro en {ruta_img}: {e}")

        if not embeddings:
            print(f"❌ Sin embeddings válidos para {estudiante_id}")
            continue

        # Centroide L2-normalizado
        centroide = np.mean(embeddings, axis=0)
        centroide = centroide / np.linalg.norm(centroide)

        coleccion.upsert(
            ids=[estudiante_id],
            embeddings=[centroide.tolist()],
            metadatas=[{"nombre": estudiante_id, "muestras": len(embeddings)}]
        )
        print(f"✅ Enrolado: {estudiante_id} ({len(embeddings)} fotos)")

if __name__ == "__main__":
    enrolar_estudiantes()