import os
import zipfile
import shutil
import xml.etree.ElementTree as ET
from collections import defaultdict
from sklearn.model_selection import train_test_split

def download_and_prepare_data(target_dir='data', val_ratio=0.15, test_ratio=0.15, seed=42):
    """
    Если data/ уже есть и содержит train/val/test – пропускает.
    Иначе ищет face-mask-detection.zip, распаковывает, читает XML-аннотации из папки annotations/,
    определяет класс для каждого изображения и раскладывает по папкам train/val/test.
    """
    target_dir = os.path.abspath(target_dir)
    
    # Проверка на уже подготовленные данные
    if (os.path.exists(target_dir) and
        all(os.path.exists(os.path.join(target_dir, split)) for split in ['train', 'val', 'test'])):
        print(f"✅ Данные уже подготовлены в {target_dir}. Пропускаем загрузку.")
        return

    zip_path = 'face-mask-detection.zip'
    if not os.path.exists(zip_path):
        print("\n❌ Файл face-mask-detection.zip не найден.")
        print("\nСкачайте датасет с Kaggle вручную:")
        print("   https://www.kaggle.com/datasets/andrewmvd/face-mask-detection")
        print("   и поместите ZIP-архив в корень проекта.")
        print("\nЗатем запустите скрипт снова.")
        return

    # Распаковка
    print("📦 Распаковка face-mask-detection.zip...")
    extract_dir = 'face-mask-detection_temp'
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(extract_dir)

    # Папки после распаковки: images/ и annotations/
    images_dir = os.path.join(extract_dir, 'images')
    annotations_dir = os.path.join(extract_dir, 'annotations')
    
    if not os.path.exists(images_dir):
        raise FileNotFoundError("Папка images не найдена в архиве.")
    if not os.path.exists(annotations_dir):
        raise FileNotFoundError("Папка annotations не найдена в архиве.")

    # Собираем XML-файлы
    xml_files = [f for f in os.listdir(annotations_dir) if f.lower().endswith('.xml')]
    if not xml_files:
        raise FileNotFoundError("В папке annotations нет XML-файлов.")

    # Сопоставляем имя изображения с классом (берём первый объект)
    # Классы: 0=without_mask, 1=with_mask, 2=mask_weared_incorrect
    class_mapping = {0: 'none', 1: 'correct', 2: 'incorrect'}
    file_class = {}

    for xml_file in xml_files:
        xml_path = os.path.join(annotations_dir, xml_file)
        try:
            tree = ET.parse(xml_path)
            root = tree.getroot()
            # Ищем имя изображения – обычно в теге filename
            filename_elem = root.find('filename')
            if filename_elem is None:
                # попробуем другой путь
                continue
            image_name = filename_elem.text
            # Ищем объекты
            objects = root.findall('object')
            if not objects:
                continue
            # Берём первый объект
            obj = objects[0]
            name_elem = obj.find('name')
            if name_elem is None:
                continue
            class_name = name_elem.text  # может быть 'with_mask', 'without_mask', 'mask_weared_incorrect'
            # Преобразуем строку в число
            if class_name == 'with_mask':
                cls = 1
            elif class_name == 'without_mask':
                cls = 0
            elif class_name == 'mask_weared_incorrect':
                cls = 2
            else:
                continue
            file_class[image_name] = class_mapping[cls]
        except Exception as e:
            print(f"⚠️ Ошибка парсинга {xml_file}: {e}")

    if not file_class:
        raise RuntimeError("Не удалось извлечь классы из XML-файлов. Проверьте структуру XML.")

    all_files = list(file_class.keys())
    all_labels = [file_class[f] for f in all_files]

    # Разбиение
    train_files, temp_files, train_labels, temp_labels = train_test_split(
        all_files, all_labels,
        test_size=val_ratio + test_ratio,
        random_state=seed,
        stratify=all_labels
    )
    val_files, test_files, val_labels, test_labels = train_test_split(
        temp_files, temp_labels,
        test_size=test_ratio / (val_ratio + test_ratio),
        random_state=seed,
        stratify=temp_labels
    )

    # Создание целевой структуры
    for split in ['train', 'val', 'test']:
        for cls in ['correct', 'incorrect', 'none']:
            os.makedirs(os.path.join(target_dir, split, cls), exist_ok=True)

    def copy_files(files, labels, split):
        for fname, cls in zip(files, labels):
            src = os.path.join(images_dir, fname)
            dst = os.path.join(target_dir, split, cls, fname)
            if os.path.exists(src):
                shutil.copy(src, dst)
            else:
                print(f"⚠️ Пропущен файл {fname} (не найден в images/)")

    copy_files(train_files, train_labels, 'train')
    copy_files(val_files, val_labels, 'val')
    copy_files(test_files, test_labels, 'test')

    # Удаляем временную папку
    shutil.rmtree(extract_dir)

    print(f"\n✅ Данные успешно подготовлены в {target_dir}")
    print(f"   Train: {len(train_files)} изображений")
    print(f"   Val:   {len(val_files)} изображений")
    print(f"   Test:  {len(test_files)} изображений")
    print("   Классы: correct, incorrect, none")

if __name__ == '__main__':
    download_and_prepare_data()