import torch

import torch

class Config:
    DATA_DIR = 'data/'
    BATCH_SIZE = 32
    NUM_EPOCHS = 60
    LEARNING_RATE = 1e-4
    WEIGHT_DECAY = 1e-4
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    NUM_CLASSES = 3
    CLASS_NAMES = ['correct', 'incorrect', 'none']
    
    MODELS_CONFIG = {
        'resnet50': {
            'name': 'resnet50',
            'input_size': 224,
            'pretrained': True,
            'drop_rate': 0.2,          # УЛУЧШЕНИЕ: dropout
            'drop_path_rate': 0.1,
        },
        'vgg16': {
            'name': 'vgg16',
            'input_size': 224,
            'pretrained': True,
            'drop_rate': 0.2,
        },
        'mobilenetv2': {
            'name': 'mobilenetv2_100',
            'input_size': 224,
            'pretrained': True,
            'drop_rate': 0.2,
        },
        'efficientnet_b0': {
            'name': 'efficientnet_b0',
            'input_size': 224,
            'pretrained': True,
            'drop_rate': 0.2,
        },
        'vit': {
            'name': 'vit_base_patch16_224',
            'input_size': 224,
            'pretrained': True,
            'drop_rate': 0.2,
            'drop_path_rate': 0.1,
        }
    }
    
    # Детектор лиц (используется MTCNN)
    FACE_DETECTOR = 'mtcnn'   # или 'opencv'