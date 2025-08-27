import cv2
import numpy as np

# ---------- Yüz Tespiti ----------
def detect_faces_with_boxes(image, scaleFactor=1.1, minNeighbors=4):
    """
    Pillow Image veya numpy array alır,
    (yüz sayısı, bounding box listesi) döndürür.
    bounding box: (x, y, w, h)
    """
    if not isinstance(image, np.ndarray):
        image = np.array(image)
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    )
    faces = face_cascade.detectMultiScale(gray, scaleFactor=scaleFactor, minNeighbors=minNeighbors)
    return len(faces), faces.tolist() if hasattr(faces, 'tolist') else faces


# ---------- Cinsiyet Tahmini ----------
# Burada basit bir OpenCV DNN modeli örneği kullanıldı.
# Bunun için "deploy_gender.prototxt" ve "gender_net.caffemodel" dosyalarının proje klasöründe bulunması gerekir.


GENDER_PROTO = "deploy_gender.prototxt"
GENDER_MODEL = "gender_net.caffemodel"
try:
    gender_net = cv2.dnn.readNetFromCaffe(GENDER_PROTO, GENDER_MODEL)
    GENDER_MODEL_LOADED = True
except:
    gender_net = None
    GENDER_MODEL_LOADED = False

GENDERS = ["Erkek", "Kadın"]

def predict_gender(face_img):
    if not GENDER_MODEL_LOADED:
        return "Bilinmiyor", 0.0

    blob = cv2.dnn.blobFromImage(face_img, 1.0, (227, 227),
                                 (78.426, 87.769, 114.896), swapRB=True)
    gender_net.setInput(blob)
    preds = gender_net.forward()
    i = preds[0].argmax()
    confidence = preds[0][i]
    return GENDERS[i], float(confidence)


# ---------- Baskın Renk ----------
def get_dominant_color(image, k=4):
    """
    Görseldeki baskın rengi KMeans ile bulur.
    """
    if not isinstance(image, np.ndarray):
        image = np.array(image)
    img = image.reshape((-1, 3))
    img = np.float32(img)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
    _, labels, centers = cv2.kmeans(img, k, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)
    counts = np.bincount(labels.flatten())
    dominant = centers[np.argmax(counts)]
    return tuple(map(int, dominant))
