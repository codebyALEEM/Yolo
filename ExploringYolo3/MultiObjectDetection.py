import cv2
from ultralytics import YOLO

# Load the YOLO model
model = YOLO(r"C:\Users\VICTUS\Desktop\mastering git\Practise git\Yolo\ExploringYolo3\yolo11n.pt")   # Make sure yolo11n.pt is in your working directory or give full path

# Open the video file
cap = cv2.VideoCapture(r"C:\Users\VICTUS\Desktop\mastering git\Practise git\Yolo\ExploringYolo3\MultiObjectTest.mp4")  # <-- Change this path

cv2.namedWindow("Tracking", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Tracking", 1280, 720)

while cap.isOpened():
    success, frame = cap.read()

    if not success:
        print("Video ended or failed to read frame.")
        break

    # YOLO tracking
    results = model.track(frame, persist=True)

    # Draw bounding boxes, IDs, etc.
    annotated_frame = results[0].plot()

    # Show output
    cv2.imshow("Tracking", annotated_frame)

    # Quit on 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
