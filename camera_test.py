import cv2

cap = cv2.VideoCapture(0) # Try 0, 1, or -1 if 0 doesn't work

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame. Is another app using the camera?")
        break
    
    cv2.imshow("Plain Camera Test", frame)
    
    # Press 'q' to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()