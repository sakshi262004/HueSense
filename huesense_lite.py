import cv2
import numpy as np
from sklearn.cluster import KMeans
import matplotlib.colors as mcolors
from ultralytics import YOLO

# Basic colors for matching
basic_colors = {
    "red": (255, 0, 0),
    "green": (0, 128, 0),
    "blue": (0, 0, 255),
    "yellow": (255, 255, 0),
    "orange": (255, 165, 0),
    "pink": (255, 192, 203),
    "purple": (128, 0, 128),
    "brown": (165, 42, 42),
    "black": (0, 0, 0),
    "white": (255, 255, 255),
    "gray": (128, 128, 128)
}

def closest_color_name(rgb_color):
    min_dist = float('inf')
    closest_name = None
    for name, rgb_val in basic_colors.items():
        dist = np.linalg.norm(np.array(rgb_color) - np.array(rgb_val))
        if dist < min_dist:
            min_dist = dist
            closest_name = name
    return closest_name

def lab_to_rgb(lab_color):
    lab = np.uint8([[lab_color]])
    rgb = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    return tuple(int(c) for c in rgb[0][0])

class Tracker:
    def __init__(self, model_path='yolov8n.pt'):
        self.model = YOLO(model_path)

    def find_dominant_color(self, img, box):
        x1, y1, x2, y2 = box
        crop = img[y1:y2, x1:x2]
        if crop.size == 0:
            return None

        # Blur to reduce noise
        crop_blur = cv2.GaussianBlur(crop, (7,7), 0)

        # Convert to LAB color space
        lab_crop = cv2.cvtColor(crop_blur, cv2.COLOR_BGR2LAB)
        data = lab_crop.reshape((-1, 3))

        # KMeans clustering
        clt = KMeans(n_clusters=2, n_init=5)
        clt.fit(data)
        counts = np.bincount(clt.labels_)
        dominant_lab = clt.cluster_centers_[np.argmax(counts)]

        return dominant_lab

    def track(self):
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("Cannot open camera")
            return

        while True:
            ret, frame = cap.read()
            if not ret:
                print("Can't receive frame, exiting ...")
                break

            results = self.model(frame)[0]
            boxes = results.boxes.xyxy.cpu().numpy()  # xyxy format

            for box in boxes:
                x1, y1, x2, y2 = map(int, box)
                cv2.rectangle(frame, (x1,y1), (x2,y2), (0,255,0), 2)

                dominant_lab = self.find_dominant_color(frame, (x1,y1,x2,y2))
                if dominant_lab is not None:
                    dominant_rgb = lab_to_rgb(dominant_lab)
                    color_name = closest_color_name(dominant_rgb)

                    cv2.putText(frame, f"{color_name}", (x1, y1 - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

            cv2.imshow("HueSense - Color Tracker", frame)
            if cv2.waitKey(1) & 0xFF == 27:  # ESC to quit
                break

        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    tracker = Tracker()
    tracker.track()
