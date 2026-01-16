import cv2 #opencv library for computer vision
from ultralytics import YOLO #ultralytics YOLO library
from datetime import datetime #datetime module - for screenshot timestamp
import os #OS module - for creating screenshot directory
import math #math module - for calculating distance

#load trained YOLO model from specified path
model = YOLO("runs/detect/train/weights/best.pt")

#directory where screenshots will be saved
screenshot_dir = "screenshots"
#create folder if it doesnt exist
os.makedirs(screenshot_dir, exist_ok=True)

#opens webcam index 0 means default camera
cap = cv2.VideoCapture(0)

#calibrate px/cm
CM_PER_PIXEL = 0.02

#main loop it continuously read frames from webcam
while True:
    ret, frame = cap.read() #captures frame
    if not ret:
        break #exit loop if frame not captured

    #run YOLO object detection on frame
    results = model.predict(frame, conf=0.65, verbose=False)
    result = results[0] #get first result

    centers = [] #store center points of detected objects

    #iterate through detected bounding boxes
    for box in result.boxes:
        cls = int(box.cls[0].item()) #class ID
        label = result.names[cls] #class name - label
        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()  #bounding box coordinates
        conf = box.conf[0].item()  #confidence score

        #draw bounding box around detected object
        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
        #display label and confidence above box
        cv2.putText(frame, f"{label} {conf:.2f}", (int(x1), int(y1) - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

        #calculate center point of bounding box
        cx = int((x1 + x2) / 2)
        cy = int((y1 + y2) / 2)
        centers.append((cx, cy)) #saves center coordinates
        #draws red dot at center
        cv2.circle(frame, (cx, cy), 5, (0, 0, 255), -1)

    #calculate Euclidean distances between all pairs of detected objects
    for i in range(len(centers)):
        for j in range(i + 1, len(centers)):
            (xA, yA), (xB, yB) = centers[i], centers[j]
            #distance in pixels
            dist_px = math.sqrt((xA - xB) ** 2 + (yA - yB) ** 2)
            #convert to centimeters using calibration factor
            dist_cm = dist_px * CM_PER_PIXEL

            #draws blue line between two centers
            cv2.line(frame, (xA, yA), (xB, yB), (255, 0, 0), 2)
            #displays distance text at midpoint of line
            midX, midY = (xA + xB) // 2, (yA + yB) // 2
            cv2.putText(frame, f"{dist_cm:.2f} cm", (midX, midY),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)

    #shows the processed frame in window
    cv2.imshow("Live Paper Clip Detection", frame)

    #keyboard input handling
    key = cv2.waitKey(1) & 0xFF
    if key == 27 or key == ord('q'): #"ESC" or "q" to quit
        break
    elif key == 13: #"Enter" key to save screenshot
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        filename = os.path.join(screenshot_dir, f"screenshot_{timestamp}.jpg")
        cv2.imwrite(filename, frame) #save current frame as image
        print(f"Screenshot saved as {filename}")

#release webcam and close all opencv windows
cap.release()
cv2.destroyAllWindows()
