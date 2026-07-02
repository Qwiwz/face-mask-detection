import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import json
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from src.train import ModelTrainer
from src.config import Config

def compute_multiclass_metrics(y_true, y_pred, classes):
    cm = confusion_matrix(y_true, y_pred)
    acc = accuracy_score(y_true, y_pred)
    prec_macro = precision_score(y_true, y_pred, average='macro', zero_division=0)
    rec_macro = recall_score(y_true, y_pred, average='macro', zero_division=0)
    f1_macro = f1_score(y_true, y_pred, average='macro', zero_division=0)
    prec_weighted = precision_score(y_true, y_pred, average='weighted', zero_division=0)
    rec_weighted = recall_score(y_true, y_pred, average='weighted', zero_division=0)
    f1_weighted = f1_score(y_true, y_pred, average='weighted', zero_division=0)
    return {
        'accuracy': acc,
        'precision_macro': prec_macro,
        'recall_macro': rec_macro,
        'f1_macro': f1_macro,
        'precision_weighted': prec_weighted,
        'recall_weighted': rec_weighted,
        'f1_weighted': f1_weighted,
        'confusion_matrix': cm
    }

def plot_confusion_matrix(cm, class_names, model_name):
    plt.figure(figsize=(8,6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title(f'Confusion Matrix - {model_name}')
    plt.savefig(f'results/cm_{model_name}.png', dpi=150, bbox_inches='tight')
    plt.close()

def evaluate_all_models():
    results = {}
    for model_name in Config.MODELS_CONFIG.keys():
        print(f"\nEvaluating {model_name}...")
        trainer = ModelTrainer(model_name)
        y_pred, y_true = trainer.evaluate_test()
        metrics = compute_multiclass_metrics(y_true, y_pred, Config.CLASS_NAMES)
        results[model_name] = metrics
        plot_confusion_matrix(metrics['confusion_matrix'], Config.CLASS_NAMES, model_name)
        print(f"  Accuracy: {metrics['accuracy']:.4f}")
        print(f"  F1-macro: {metrics['f1_macro']:.4f}")
    
    # Сводная таблица
    df = pd.DataFrame({
        m: {
            'Accuracy': results[m]['accuracy'],
            'F1-macro': results[m]['f1_macro'],
            'Prec-macro': results[m]['precision_macro'],
            'Rec-macro': results[m]['recall_macro']
        } for m in results
    }).T
    df.to_csv('results/metrics_comparison.csv')
    
    # График
    df[['Accuracy', 'F1-macro', 'Prec-macro', 'Rec-macro']].plot(kind='bar', figsize=(12,6))
    plt.title('Model Comparison (3 classes)')
    plt.ylabel('Score')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig('results/model_comparison.png', dpi=150)
    plt.close()
    return results

if __name__ == '__main__':
    os.makedirs('results', exist_ok=True)
    evaluate_all_models()