import os
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.optim.lr_scheduler import CosineAnnealingLR
import timm
from tqdm import tqdm
import time
import json
import numpy as np
from src.dataset import create_dataloaders
from src.config import Config

# УЛУЧШЕНИЕ: Focal Loss для борьбы с дисбалансом
class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = (1 - pt) ** self.gamma * ce_loss
        return focal_loss.mean()

# УЛУЧШЕНИЕ: MixUp
def mixup_data(x, y, alpha=0.2):
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1
    batch_size = x.size()[0]
    index = torch.randperm(batch_size).to(x.device)
    mixed_x = lam * x + (1 - lam) * x[index, :]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam

class ModelTrainer:
    def __init__(self, model_name):
        self.model_name = model_name
        self.cfg = Config
        self.device = self.cfg.DEVICE
        model_cfg = self.cfg.MODELS_CONFIG[model_name]
        self.input_size = model_cfg['input_size']
    
        # Собираем параметры для модели
        drop_rate = model_cfg.get('drop_rate', 0.0)
        drop_path_rate = model_cfg.get('drop_path_rate', None)
    
        model_kwargs = {
            'pretrained': model_cfg['pretrained'],
            'num_classes': self.cfg.NUM_CLASSES,
            'drop_rate': drop_rate,
        }
        # Передаём drop_path_rate только если он указан в конфиге
        if drop_path_rate is not None:
            model_kwargs['drop_path_rate'] = drop_path_rate
    
        self.model = timm.create_model(
            model_cfg['name'],
            **model_kwargs
        )
        self.model.to(self.device)
    
        self.train_loader, self.val_loader, self.test_loader, self.classes = \
            create_dataloaders(self.cfg.DATA_DIR, self.cfg.BATCH_SIZE, self.input_size)
    
        # Остальной код без изменений...
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=self.cfg.LEARNING_RATE,
            weight_decay=self.cfg.WEIGHT_DECAY
        )
        self.scheduler = CosineAnnealingLR(self.optimizer, T_max=self.cfg.NUM_EPOCHS)
        self.history = {'train_loss': [], 'val_loss': [], 'val_acc': []}
    
    def train_one_epoch(self):
        self.model.train()
        total_loss = 0
        for images, labels in tqdm(self.train_loader, desc=f'Training {self.model_name}'):
            images, labels = images.to(self.device), labels.to(self.device)
            
            # УЛУЧШЕНИЕ: применяем MixUp
            images, targets_a, targets_b, lam = mixup_data(images, labels, alpha=0.2)
            
            self.optimizer.zero_grad()
            outputs = self.model(images)
            
            # УЛУЧШЕНИЕ: MixUp-лосс
            loss = lam * self.criterion(outputs, targets_a) + (1 - lam) * self.criterion(outputs, targets_b)
            
            loss.backward()
            self.optimizer.step()
            total_loss += loss.item()
        return total_loss / len(self.train_loader)
    
    def validate(self):
        self.model.eval()
        val_loss = 0
        correct = 0
        total = 0
        with torch.no_grad():
            for images, labels in self.val_loader:
                images, labels = images.to(self.device), labels.to(self.device)
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)
                val_loss += loss.item()
                _, preds = torch.max(outputs, 1)
                total += labels.size(0)
                correct += (preds == labels).sum().item()
        return val_loss / len(self.val_loader), correct / total
    
    def train(self):
        best_acc = 0
        os.makedirs('models', exist_ok=True)
        for epoch in range(self.cfg.NUM_EPOCHS):
            print(f"\nEpoch {epoch+1}/{self.cfg.NUM_EPOCHS}")
            train_loss = self.train_one_epoch()
            val_loss, val_acc = self.validate()
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)
            self.scheduler.step()  # УЛУЧШЕНИЕ: обновляем learning rate
            print(f"Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")
            if val_acc > best_acc:
                best_acc = val_acc
                torch.save(self.model.state_dict(), f'models/{self.model_name}_best.pth')
                print(f"✓ Saved best model (acc={val_acc:.4f})")
        return self.history
    
    def evaluate_test(self):
        self.model.load_state_dict(torch.load(f'models/{self.model_name}_best.pth'))
        self.model.eval()
        all_preds, all_labels = [], []
        with torch.no_grad():
            for images, labels in self.test_loader:
                images = images.to(self.device)
                outputs = self.model(images)
                _, preds = torch.max(outputs, 1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.numpy())
        return all_preds, all_labels
    
    def measure_inference_time(self, n=100):
        self.model.eval()
        dummy = torch.randn(1, 3, self.input_size, self.input_size).to(self.device)
        for _ in range(10):
            _ = self.model(dummy)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        start = time.time()
        for _ in range(n):
            _ = self.model(dummy)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        elapsed = time.time() - start
        return (elapsed / n) * 1000

def train_all_models():
    results = {}
    for model_name in Config.MODELS_CONFIG.keys():
        print(f"\n{'='*50}\nTraining {model_name}\n{'='*50}")
        trainer = ModelTrainer(model_name)
        trainer.train()
        preds, labels = trainer.evaluate_test()
        from sklearn.metrics import accuracy_score
        acc = accuracy_score(labels, preds)
        inf_time = trainer.measure_inference_time()
        n_params = sum(p.numel() for p in trainer.model.parameters())
        results[model_name] = {
            'accuracy': acc,
            'inference_time_ms': inf_time,
            'params_m': n_params / 1e6
        }
        print(f"Test Acc: {acc:.4f}, Time: {inf_time:.2f} ms, Params: {n_params/1e6:.2f}M")
    with open('results/summary.json', 'w') as f:
        json.dump(results, f, indent=2)
    return results

if __name__ == '__main__':
    os.makedirs('results', exist_ok=True)
    train_all_models()