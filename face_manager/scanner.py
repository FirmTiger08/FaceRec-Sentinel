import cv2
import numpy as np
import time
from deepface import DeepFace

def scan_face(name, total_needed=20):
    """
    Opens a camera window to capture face embeddings.
    Returns the averaged 'master_vector' or None if cancelled.
    """
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    captured_embeddings = []
    
    # UI Text colors
    color_green = (0, 255, 0)
    color_neon = (0, 243, 255)

    print(f"--- Starting Biometric Scan for {name} ---")
    
    while len(captured_embeddings) < total_needed:
        ret, frame = cap.read()
        if not ret: break

        # Add HUD overlay to the scanner
        cv2.putText(frame, f"SCANNING: {name}", (50, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color_neon, 2)
        cv2.rectangle(frame, (160, 100), (480, 380), color_neon, 1) # Target area

        try:
            results = DeepFace.represent(
                img_path = frame, 
                model_name = "Facenet512", 
                detector_backend = "opencv",
                enforce_detection = False,
                align = True
            )
            
            if results and results[0]["face_confidence"] > 0.4:
                face_area = results[0]["facial_area"]
                x, y, w, h = face_area['x'], face_area['y'], face_area['w'], face_area['h']
                
                captured_embeddings.append(results[0]["embedding"])
                
                # Visual Feedback
                cv2.rectangle(frame, (x, y), (x+w, y+h), color_green, 2)
                cv2.putText(frame, f"DATA PKTS: {len(captured_embeddings)}/{total_needed}", (x, y-10), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color_green, 2)
            else:
                cv2.putText(frame, "STATUS: POSITIONING...", (50, 450), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

        except Exception:
            pass

        cv2.imshow("Biometric Enrollment HUD", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'): 
            cap.release()
            cv2.destroyAllWindows()
            return None

    cap.release()
    cv2.destroyAllWindows()

    if len(captured_embeddings) == total_needed:
        return np.mean(captured_embeddings, axis=0).tolist()
    return None
