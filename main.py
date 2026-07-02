#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
main.py – Главный скрипт для управления всеми этапами задания №7
          (3 класса: correct / incorrect / none)

Запуск:
    python main.py --all          # полный пайплайн (загрузка данных, обучение, оценка, сравнение)
    python main.py --download     # только загрузка данных
    python main.py --train        # только обучение
    python main.py --evaluate     # только оценка и метрики
    python main.py --compare      # только сравнение подходов

После выполнения всех этапов:
    streamlit run app/streamlit_app.py
"""

import os
import sys
import argparse

# Добавляем корневую папку проекта в sys.path,
# чтобы импорты вида "from src.xxx" работали гарантированно.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def main():
    parser = argparse.ArgumentParser(description='Face Mask Detection Pipeline (3 classes)')
    parser.add_argument('--download', action='store_true', help='Скачать и подготовить датасет')
    parser.add_argument('--train', action='store_true', help='Обучить 5 архитектур')
    parser.add_argument('--evaluate', action='store_true', help='Оценить модели и построить графики')
    parser.add_argument('--compare', action='store_true', help='Сравнить классификацию vs детекцию')
    parser.add_argument('--all', action='store_true', help='Выполнить все этапы')
    args = parser.parse_args()
    
    # Создаём служебные папки
    os.makedirs('models', exist_ok=True)
    os.makedirs('results', exist_ok=True)
    
    # ==================== 1. ЗАГРУЗКА ДАННЫХ ====================
    if args.download or args.all:
        print("\n📥 Загрузка данных...")
        from src.download_data import download_and_prepare_data
        download_and_prepare_data()
    
    # ==================== 2. ОБУЧЕНИЕ МОДЕЛЕЙ ====================
    if args.train or args.all:
        print("\n🧠 Обучение моделей...")
        from src.train import train_all_models
        train_all_models()
    
    # ==================== 3. ОЦЕНКА МОДЕЛЕЙ ====================
    if args.evaluate or args.all:
        print("\n📊 Оценка моделей...")
        from src.evaluate import evaluate_all_models
        evaluate_all_models()
    
    # ==================== 4. СРАВНЕНИЕ ПОДХОДОВ ====================
    if args.compare or args.all:
        print("\n🔍 Сравнение подходов...")
        from src.detection_approach import compare_approaches
        compare_approaches()
    
    print("\n✅ Все этапы завершены!")
    print("   Модели сохранены в папке 'models/'")
    print("   Результаты (метрики, графики) – в папке 'results/'")
    print("   Для запуска демо-приложения выполните:")
    print("   streamlit run app/streamlit_app.py")

if __name__ == '__main__':
    main()