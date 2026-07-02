import os
import cv2
import torch
import numpy as np
from PIL import Image
from tqdm import tqdm
from sklearn.metrics import accuracy_score, classification_report
from src.config import Config
from src.train import ModelTrainer
from src.dataset import get_transforms
import time
import json

class FaceDetectorClassifier:
    def __init__(self, model_name):
        self.device = Config.DEVICE
        self.class_names = Config.CLASS_NAMES
        self.model_name = model_name
        # Загружаем модель через ModelTrainer (для структуры и весов)
        self.trainer = ModelTrainer(model_name)
        self.classifier = self.trainer.model
        self.classifier.load_state_dict(torch.load(f'models/{model_name}_best.pth', map_location=self.device))
        self.classifier.to(self.device)
        self.classifier.eval()
        self.input_size = Config.MODELS_CONFIG[model_name]['input_size']
        # Создаём трансформации без аугментаций (только ресайз + нормализация)
        self.transform = get_transforms(self.input_size, is_train=False)
        # Детектор лиц OpenCV
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )

    def detect_faces(self, image):
        """Возвращает список координат лиц (x, y, w, h) используя OpenCV"""
        if isinstance(image, str):
            img = cv2.imread(image)
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        else:
            img = np.array(image)
            gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        faces = self.face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
        return faces, img

    def classify_face(self, face_img):
        """Классифицирует одно лицо (face_img – numpy array в RGB)"""
        if isinstance(face_img, np.ndarray):
            face_img = Image.fromarray(face_img)
        input_tensor = self.transform(face_img).unsqueeze(0).to(self.device)
        with torch.no_grad():
            outputs = self.classifier(input_tensor)
            probs = torch.softmax(outputs, dim=1)
            pred = torch.argmax(probs, dim=1).item()
        return pred, probs.cpu().numpy()[0]

    def predict_image(self, image_path):
        boxes, img = self.detect_faces(image_path)
        results = []
        for (x, y, w, h) in boxes:
            face_crop = img[y:y+h, x:x+w]
            if face_crop.size == 0:
                continue
            # OpenCV возвращает BGR, преобразуем в RGB
            face_crop_rgb = cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB)
            pred, probs = self.classify_face(face_crop_rgb)
            results.append({
                'box': (x, y, w, h),
                'class': self.class_names[pred],
                'confidence': probs[pred],
                'probabilities': probs.tolist()
            })
        return results

    def evaluate_on_test_set(self, test_dir):
        """Оценка детекционного подхода на тестовых данных (папки классов)"""
        y_true, y_pred = [], []
        total_time = 0
        n_images = 0
        for class_idx, class_name in enumerate(self.class_names):
            class_path = os.path.join(test_dir, class_name)
            if not os.path.exists(class_path):
                continue
            for img_file in tqdm(os.listdir(class_path), desc=f'Detecting {class_name}'):
                img_path = os.path.join(class_path, img_file)
                start = time.time()
                detections = self.predict_image(img_path)
                end = time.time()
                total_time += (end - start)
                n_images += 1
                # Если лиц не найдено – считаем, что маски нет (none)
                if len(detections) == 0:
                    y_pred.append(2)  # none
                else:
                    # Берём первое найденное лицо (или можно голосование)
                    pred_idx = self.class_names.index(detections[0]['class'])
                    y_pred.append(pred_idx)
                y_true.append(class_idx)
        avg_time = total_time / n_images * 1000  # ms
        acc = accuracy_score(y_true, y_pred)
        report = classification_report(y_true, y_pred, target_names=self.class_names, zero_division=0)
        return {
            'accuracy': acc,
            'avg_time_ms': avg_time,
            'classification_report': report,
            'y_true': y_true,
            'y_pred': y_pred
        }

def compare_approaches():
    """Сравнивает классификационный и детекционный подходы для лучшей модели."""
    # Выбираем модель с наивысшей accuracy из summary.json
    if os.path.exists('results/summary.json'):
        with open('results/summary.json', 'r') as f:
            summary = json.load(f)
        best_model = max(summary, key=lambda x: summary[x]['accuracy'])
        print(f"Используем лучшую модель: {best_model} (accuracy = {summary[best_model]['accuracy']:.4f})")
    else:
        best_model = 'vit'  # fallback
        print(f"Файл summary.json не найден, используем {best_model}")

    print("\n=== Comparison of Approaches ===")

    # 1. Классификационный подход (уже обучен)
    trainer = ModelTrainer(best_model)
    y_true_cls, y_pred_cls = trainer.evaluate_test()
    acc_cls = accuracy_score(y_true_cls, y_pred_cls)
    print(f"Classification approach (whole image) accuracy: {acc_cls:.4f}")

    # 2. Детекционный подход
    detector = FaceDetectorClassifier(best_model)
    test_dir = os.path.join(Config.DATA_DIR, 'test')
    if not os.path.exists(test_dir):
        print(f"Тестовая папка {test_dir} не найдена, пропускаем детекцию.")
        return
    res_det = detector.evaluate_on_test_set(test_dir)
    print(f"Detection approach (face + classify) accuracy: {res_det['accuracy']:.4f}")
    print(f"Detection avg time per image: {res_det['avg_time_ms']:.2f} ms")

    # Сохраняем сравнение
    comparison = {
        'best_model': best_model,
        'classification_accuracy': acc_cls,
        'detection_accuracy': res_det['accuracy'],
        'detection_avg_time_ms': res_det['avg_time_ms'],
        'detection_report': res_det['classification_report']
    }
    with open('results/approach_comparison.json', 'w') as f:
        json.dump(comparison, f, indent=2)

    print("\n=== Detection Classification Report ===")
    print(res_det['classification_report'])
    return comparison

if __name__ == '__main__':
    compare_approaches()