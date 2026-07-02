import torch
import timm
from PIL import Image
import torchvision.transforms as transforms
import cv2
import numpy as np
from src.config import Config

class FaceMaskClassifier:
    def __init__(self, model_name='vit', model_path=None, approach='classification'):
        self.device = Config.DEVICE
        self.class_names = Config.CLASS_NAMES
        self.approach = approach
        model_cfg = Config.MODELS_CONFIG[model_name]
        self.input_size = model_cfg['input_size']
        
        self.model = timm.create_model(model_cfg['name'], pretrained=False, num_classes=Config.NUM_CLASSES)
        if model_path is None:
            model_path = f'models/{model_name}_best.pth'
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model.to(self.device)
        self.model.eval()
        
        self.transform = transforms.Compose([
            transforms.Resize((self.input_size, self.input_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        if approach == 'detection':
            self.face_cascade = cv2.CascadeClassifier(
                cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
            )

    def predict_classification(self, image):
        if isinstance(image, str):
            image = Image.open(image).convert('RGB')
        elif isinstance(image, np.ndarray):
            image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        input_tensor = self.transform(image).unsqueeze(0).to(self.device)
        with torch.no_grad():
            outputs = self.model(input_tensor)
            probs = torch.softmax(outputs, dim=1)
            pred = torch.argmax(probs, dim=1).item()
        return {
            'class': self.class_names[pred],
            'confidence': probs[0][pred].item(),
            'probabilities': probs.cpu().numpy()[0].tolist()
        }

    def predict_detection(self, image):
        if isinstance(image, str):
            img = cv2.imread(image)
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        else:
            img = np.array(image)
            gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        faces = self.face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30,30))
        results = []
        for (x, y, w, h) in faces:
            crop = img[y:y+h, x:x+w]
            if crop.size == 0:
                continue
            # преобразуем в RGB
            crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB) if len(crop.shape)==3 else crop
            crop_pil = Image.fromarray(crop_rgb)
            input_tensor = self.transform(crop_pil).unsqueeze(0).to(self.device)
            with torch.no_grad():
                outputs = self.model(input_tensor)
                probs = torch.softmax(outputs, dim=1)
                pred = torch.argmax(probs, dim=1).item()
            results.append({
                'box': (x, y, w, h),
                'class': self.class_names[pred],
                'confidence': probs[0][pred].item(),
                'probabilities': probs.cpu().numpy()[0].tolist()
            })
        return results

    def predict(self, image):
        if self.approach == 'classification':
            return self.predict_classification(image)
        else:
            return self.predict_detection(image)