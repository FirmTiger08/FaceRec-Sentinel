import cv2
import chromadb
import numpy as np
import requests
from deepface import DeepFace
from collections import deque
import time

# --- CONFIGURATION ---
MODEL_NAME = "Facenet512"
DISTANCE_THRESHOLD = 0.35  # Production threshold for Facenet512 Cosine
DB_PATH = "./db"
COLLECTION_NAME = "faceoff_production" # Matches db_utils.py
DJANGO_API_URL = "http://127.0.0.1:9999/api/people/"

# --- CACHE ---
user_cache = {} # id: {name, age, fun_fact}

def get_user_data(user_id):
    """Fetches user metadata from Django API or cache."""
    if user_id in user_cache:
        return user_cache[user_id]
    
    try:
        response = requests.get(f"{DJANGO_API_URL}{user_id}/")
        if response.status_code == 200:
            data = response.json()
            user_cache[user_id] = data
            return data
    except Exception as e:
        print(f"API Error: {e}")
    return None

class FaceTracker:
    def __init__(self):
        self.faces = {} # id: data
        self.next_id = 0

    def update(self, detected_faces):
        updated_faces = []
        for face in detected_faces:
            best_id = None
            min_dist = 80
            for fid, fdata in self.faces.items():
                d = np.linalg.norm(np.array(face["centroid"]) - np.array(fdata["centroid"]))
                if d < min_dist:
                    min_dist = d
                    best_id = fid
            
            if best_id is not None:
                self.faces[best_id].update({
                    "centroid": face["centroid"],
                    "last_seen": time.time(),
                    "rect": face["rect"],
                    "dist": face["dist"]
                })
                self.faces[best_id]["buffer"].append(face["raw_id"])
                face_id = best_id
            else:
                face_id = self.next_id
                self.faces[face_id] = {
                    "buffer": deque([face["raw_id"]], maxlen=10),
                    "centroid": face["centroid"],
                    "last_seen": time.time(),
                    "rect": face["rect"],
                    "dist": face["dist"]
                }
                self.next_id += 1
            
            # Smoothing
            id_counts = {}
            for rid in self.faces[face_id]["buffer"]:
                id_counts[rid] = id_counts.get(rid, 0) + 1
            final_id = max(id_counts, key=id_counts.get)
            
            updated_faces.append({
                "id": face_id,
                "db_id": final_id,
                "rect": self.faces[face_id]["rect"],
                "dist": self.faces[face_id]["dist"]
            })

        self.faces = {fid: fdata for fid, fdata in self.faces.items() if time.time() - fdata["last_seen"] < 1.0}
        return updated_faces

def draw_hud(frame, face_data):
    x, y, w, h = face_data["rect"]
    db_id = face_data["db_id"]
    color_neon = (0, 243, 255)
    color_pink = (255, 0, 255)

    # 1. Corner Brackets
    l = 25
    cv2.line(frame, (x, y), (x+l, y), color_neon, 2)
    cv2.line(frame, (x, y), (x, y+l), color_neon, 2)
    cv2.line(frame, (x+w, y), (x+w-l, y), color_neon, 2)
    cv2.line(frame, (x+w, y), (x+w, y+l), color_neon, 2)
    cv2.line(frame, (x, y+h), (x+l, y+h), color_neon, 2)
    cv2.line(frame, (x, y+h), (x, y+h-l), color_neon, 2)
    cv2.line(frame, (x+w, y+h), (x+w-l, y+h), color_neon, 2)
    cv2.line(frame, (x+w, y+h), (x+w, y+h-l), color_neon, 2)

    # 2. Scanning Effect
    scan_y = y + int((time.time() * 150) % h)
    cv2.line(frame, (x, scan_y), (x+w, scan_y), color_neon, 1)

    # 3. Profile Card (The "Deep Insight")
    if db_id != "Unknown":
        user = get_user_data(db_id)
        if user:
            # Card Background
            card_x, card_y = x + w + 10, y
            cv2.rectangle(frame, (card_x, card_y), (card_x + 300, card_y + 120), (0,0,0), -1)
            cv2.rectangle(frame, (card_x, card_y), (card_x + 300, card_y + 120), color_neon, 1)
            
            # Data
            cv2.putText(frame, f"SUBJECT: {user['name']}", (card_x+10, card_y+30), cv2.FONT_HERSHEY_DUPLEX, 0.6, color_neon, 1)
            cv2.putText(frame, f"AGE: {user['age']}", (card_x+10, card_y+60), cv2.FONT_HERSHEY_DUPLEX, 0.5, color_pink, 1)
            
            # Wrap fun fact if too long
            fact = f"DATA: {user['fun_fact']}"
            if len(fact) > 35:
                cv2.putText(frame, fact[:35], (card_x+10, card_y+90), cv2.FONT_HERSHEY_DUPLEX, 0.4, (200,200,200), 1)
                cv2.putText(frame, fact[35:70], (card_x+10, card_y+110), cv2.FONT_HERSHEY_DUPLEX, 0.4, (200,200,200), 1)
            else:
                cv2.putText(frame, fact, (card_x+10, card_y+90), cv2.FONT_HERSHEY_DUPLEX, 0.4, (200,200,200), 1)
                
            # Confidence bar
            conf = max(0, int((1.0 - face_data["dist"] / DISTANCE_THRESHOLD) * 100))
            cv2.rectangle(frame, (card_x, card_y+115), (card_x + int(3 * conf), card_y+120), color_neon, -1)
    else:
        cv2.putText(frame, "ID: UNKNOWN", (x, y-10), cv2.FONT_HERSHEY_DUPLEX, 0.6, (0,0,255), 1)

def main():
    client = chromadb.PersistentClient(path=DB_PATH)
    collection = client.get_or_create_collection(name=COLLECTION_NAME, metadata={"hnsw:space": "cosine"})
    tracker = FaceTracker()
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    
    print("SENTINEL HUD System Active. Connecting to Django API...")

    while True:
        ret, frame = cap.read()
        if not ret: break

        try:
            results = DeepFace.represent(frame, model_name=MODEL_NAME, detector_backend='opencv', enforce_detection=False)
            detected_faces = []
            for res in results:
                if res.get("face_confidence", 0) < 0.4: continue
                
                face_vec = res["embedding"]
                area = res["facial_area"]
                x, y, w, h = area['x'], area['y'], area['w'], area['h']
                
                query = collection.query(query_embeddings=[face_vec], n_results=1)
                if query['distances'] and query['distances'][0][0] < DISTANCE_THRESHOLD:
                    raw_id = query['ids'][0][0]
                    dist = query['distances'][0][0]
                else:
                    raw_id = "Unknown"
                    dist = 1.0

                detected_faces.append({
                    "centroid": (x + w//2, y + h//2),
                    "raw_id": raw_id,
                    "dist": dist,
                    "rect": (x, y, w, h)
                })

            faces_to_draw = tracker.update(detected_faces)
            for face in faces_to_draw:
                draw_hud(frame, face)

        except Exception as e:
            # print(f"Processing error: {e}")
            pass

        cv2.imshow("FaceRec - Sentinel Real-time HUD", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'): break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()