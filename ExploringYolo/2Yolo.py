from ultralytics import YOLO
import numpy

#load pretrained model  
model = YOLO("yolo11n.pt","v11")


detection_output = model.predict(source=r'C:\Users\VICTUS\Desktop\mastering git\Practise git\Yolo\ExploringYolo\img1.webp',conf=0.25,save=True)

print(detection_output)