import cv2
from ultralytics import solutions

# 1. Verify the Video Path (Ensure this file exists!)
video_path = r"C:\Users\VICTUS\Desktop\mastering git\Practise git\Yolo\ExploringYolo3\BagDetectionTest.mp4"
cap = cv2.VideoCapture(video_path)
assert cap.isOpened(), f"Error: Could not open video file at {video_path}"

# Initialize object cropper
cropper = solutions.ObjectCropper(
    show=True,  # This setting is CRITICAL for displaying the output window(s)
    model="yolo11n.pt",
    # classes 24, 26, 28 typically correspond to 'backpack', 'handbag', and 'suitcase' in COCO dataset
    classes=[24, 26, 28],
)

print("Video processing started. Look for the window(s) titled 'Ultralytics' or similar.")
print("Press the 'q' key to stop the video playback early.")

# Process video frame by frame
while cap.isOpened():
    success, im0 = cap.read()

    if not success:
        print("Video stream ended or frame could not be read.")
        break

    # The cropper processes the frame, performs detection, and updates the display (because show=True)
    results = cropper(im0)

    # 🔑 THE CRUCIAL LINE for Playback:
    # cv2.waitKey(30) pauses for 30ms, which is necessary to refresh the display
    # and makes the video appear to play at a normal speed (around 33 FPS).
    key = cv2.waitKey(30) & 0xFF
    
    # Check if the 'q' key was pressed to exit the loop
    if key == ord('q'):
        print("User stopped playback.")
        break

# Cleanup resources
cap.release()
cv2.destroyAllWindows()