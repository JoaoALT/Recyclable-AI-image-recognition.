import os
import sys
import argparse
import glob
import time
import serial
import cv2
import numpy as np
from ultralytics import YOLO

##############################
# SERIAL: ENVÍO A ESP32
##############################
esp32 = serial.Serial("COM3", 115200, timeout=1)
time.sleep(2)

##############################
# ARGUMENT PARSER
##############################
parser = argparse.ArgumentParser()
parser.add_argument('--model', required=True)
parser.add_argument('--source', required=True)
parser.add_argument('--thresh', default=0.5)
parser.add_argument('--resolution', default=None)
parser.add_argument('--record', action='store_true')
args = parser.parse_args()

model_path = args.model
img_source = args.source
min_thresh = float(args.thresh)
user_res = args.resolution
record = args.record

##############################
# LOAD MODEL
##############################
if not os.path.exists(model_path):
    print("ERROR: YOLO model not found.")
    sys.exit(0)

model = YOLO(model_path, task='detect')
labels = model.names

##############################
# DETERMINE SOURCE TYPE
##############################
img_ext_list = ['.jpg','.JPG','.jpeg','.JPEG','.png','.PNG','.bmp','.BMP']
vid_ext_list = ['.avi','.mov','.mp4','.mkv','.wmv']

if os.path.isdir(img_source):
    source_type = 'folder'

elif os.path.isfile(img_source):
    ext = os.path.splitext(img_source)[1]
    if ext in img_ext_list:
        source_type = 'image'
    elif ext in vid_ext_list:
        source_type = 'video'
    else:
        print("Unsupported file type.")
        sys.exit(0)

elif 'usb' in img_source:
    source_type = 'usb'
    usb_idx = int(img_source.replace("usb", ""))

else:
    print("Invalid source format.")
    sys.exit(0)

##############################
# RESOLUTION PARSING
##############################
resize = False
if user_res:
    resize = True
    resW, resH = map(int, user_res.split('x'))

##############################
# LOAD INPUT SOURCE
##############################
if source_type == 'image':
    imgs_list = [img_source]

elif source_type == 'folder':
    imgs_list = [f for f in glob.glob(img_source + "/*") if os.path.splitext(f)[1] in img_ext_list]

elif source_type == 'video':
    cap = cv2.VideoCapture(img_source)

elif source_type == 'usb':
    PREFERRED_BACKENDS = [
        cv2.CAP_DSHOW,
        cv2.CAP_MSMF,
        cv2.CAP_VFW,
        cv2.CAP_ANY
    ]

    cap = None
    cam_index = usb_idx

    for backend in PREFERRED_BACKENDS:
        print(f"Trying backend {backend} for camera index {cam_index}...")
        cap = cv2.VideoCapture(cam_index, backend)
        if cap.isOpened():
            print(f"SUCCESS: Opened webcam with backend {backend}")
            break

    if cap is None or not cap.isOpened():
        raise Exception("ERROR: Could not open webcam.")

    if user_res:
        cap.set(3, resW)
        cap.set(4, resH)

##############################
# YOLO DETECTION LOOP
##############################
bbox_colors = [(164,120,87), (68,148,228), (93,97,209), (178,182,133),
               (88,159,106), (96,202,231), (159,124,168), (169,162,241),
               (98,118,150), (172,176,184)]

avg_frame_rate = 0
frame_rate_buffer = []
fps_avg_len = 200
img_count = 0

last_sent = ""  # para evitar spam

while True:

    t_start = time.perf_counter()

    if source_type == 'image':
        if img_count >= len(imgs_list):
            sys.exit(0)
        frame = cv2.imread(imgs_list[img_count])
        img_count += 1

    else:
        ret, frame = cap.read()
        if not ret:
            break

    if resize:
        frame = cv2.resize(frame, (resW, resH))

    results = model(frame, verbose=False)
    detections = results[0].boxes

    best_name = None
    best_conf = 0.0

    for i in range(len(detections)):
        classidx = int(detections[i].cls.item())
        classname = labels[classidx]
        conf = detections[i].conf.item()

        if conf > min_thresh and conf > best_conf:
            best_conf = conf
            best_name = classname

    # Enviar SOLO la detección más confiable
    if best_name:
        if best_name != last_sent:
            print(f"ENVIANDO A ESP32: {best_name}")
            esp32.write((best_name + "\n").encode())
            last_sent = best_name

    # Mostrar en pantalla
    cv2.putText(frame, f"Top: {best_name}", (10,30),
                cv2.FONT_HERSHEY_SIMPLEX, .7, (0,255,255), 2)

    cv2.imshow("YOLO detection results", frame)

    key = cv2.waitKey(5)
    if key in [ord('q'), ord('Q')]:
        break

    t_stop = time.perf_counter()
    frame_rate_calc = float(1 / (t_stop - t_start))

    if len(frame_rate_buffer) >= fps_avg_len:
        frame_rate_buffer.pop(0)
    frame_rate_buffer.append(frame_rate_calc)

    avg_frame_rate = np.mean(frame_rate_buffer)

##############################
# CLEANUP
##############################
if source_type in ['video','usb']:
    cap.release()

cv2.destroyAllWindows()
