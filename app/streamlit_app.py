import sys
import os

# Добавляем корневую папку проекта в sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st
import json
import pandas as pd
from datetime import datetime
from PIL import Image
import cv2
import numpy as np
from src.inference import FaceMaskClassifier
from src.config import Config

st.set_page_config(page_title="Face Mask Detection (3 classes)", layout="wide")
st.title("🛡️ Система определения медицинской маски (3 состояния)")

# Загрузка модели
@st.cache_resource
def load_classifier(model_name='vit', approach='classification'):
    return FaceMaskClassifier(model_name=model_name, approach=approach)

# Сохранение истории
def save_history(entry):
    os.makedirs('results', exist_ok=True)
    hist_file = 'results/history.json'
    if os.path.exists(hist_file):
        with open(hist_file, 'r') as f:
            history = json.load(f)
    else:
        history = []
    history.append(entry)
    with open(hist_file, 'w') as f:
        json.dump(history, f, indent=2)

# Боковая панель
st.sidebar.header("⚙️ Настройки")
model_choice = st.sidebar.selectbox("Модель", list(Config.MODELS_CONFIG.keys()), index=4)  # по умолчанию vit
approach_choice = st.sidebar.radio("Подход", ['classification', 'detection'], 
                                   format_func=lambda x: 'Классификация (всё фото)' if x == 'classification' else 'Детекция лиц + классификация')
threshold = st.sidebar.slider("Порог уверенности", 0.0, 1.0, 0.5)

classifier = load_classifier(model_choice, approach_choice)

# Основной интерфейс
col1, col2 = st.columns([1, 1])
with col1:
    uploaded = st.file_uploader("Загрузите изображение", type=['jpg', 'jpeg', 'png'])
    if uploaded:
        image = Image.open(uploaded).convert('RGB')
        st.image(image, caption="Исходное изображение", use_container_width=True)

with col2:
    if uploaded:
        st.subheader("📊 Результат")
        with st.spinner("Анализ..."):
            result = classifier.predict(image)
        
        if approach_choice == 'classification':
            cls = result['class']
            conf = result['confidence']
            if cls == 'correct':
                st.success(f"✅ **{cls}** (корректно надета)")
            elif cls == 'incorrect':
                st.warning(f"⚠️ **{cls}** (неправильно надета)")
            else:
                st.error(f"❌ **{cls}** (отсутствует)")
            st.metric("Уверенность", f"{conf*100:.1f}%")
            save_history({
                'timestamp': datetime.now().isoformat(),
                'image_name': uploaded.name,
                'approach': approach_choice,
                'prediction': cls,
                'confidence': conf,
                'probabilities': result['probabilities']
            })
            prob_df = pd.DataFrame({
                'Класс': Config.CLASS_NAMES,
                'Вероятность': result['probabilities']
            })
            st.bar_chart(prob_df.set_index('Класс'))
        
        else:  # detection
            st.write(f"Найдено лиц: {len(result)}")
            for i, det in enumerate(result):
                st.write(f"Лицо {i+1}: **{det['class']}** (уверенность {det['confidence']*100:.1f}%)")
            save_history({
                'timestamp': datetime.now().isoformat(),
                'image_name': uploaded.name,
                'approach': approach_choice,
                'num_faces': len(result),
                'predictions': [d['class'] for d in result],
                'confidences': [d['confidence'] for d in result]
            })

# История и статистика
st.subheader("📜 История проверок")
hist_file = 'results/history.json'
if os.path.exists(hist_file):
    with open(hist_file, 'r') as f:
        history = json.load(f)
    if history:
        df = pd.DataFrame(history)
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        df = df.sort_values('timestamp', ascending=False)
        
        col_f1, col_f2 = st.columns(2)
        with col_f1:
            app_filter = st.selectbox("Подход", ['Все'] + list(df['approach'].unique()))
        with col_f2:
            pred_filter = st.selectbox("Результат", ['Все'] + list(df['prediction'].unique()) if 'prediction' in df.columns else ['Все'])
        
        filtered = df
        if app_filter != 'Все':
            filtered = filtered[filtered['approach'] == app_filter]
        if pred_filter != 'Все' and 'prediction' in filtered.columns:
            filtered = filtered[filtered['prediction'] == pred_filter]
        
        st.dataframe(filtered[['timestamp', 'image_name', 'approach', 'prediction', 'confidence']], use_container_width=True)
        
        st.write("### Статистика")
        total = len(df)
        if 'prediction' in df.columns:
            counts = df['prediction'].value_counts()
            col_s1, col_s2, col_s3 = st.columns(3)
            col_s1.metric("Всего проверок", total)
            for i, (cls, cnt) in enumerate(counts.items()):
                if i == 0:
                    col_s2.metric(cls, cnt, delta=f"{cnt/total*100:.1f}%")
                elif i == 1:
                    col_s3.metric(cls, cnt, delta=f"{cnt/total*100:.1f}%")
    else:
        st.info("История пуста")
else:
    st.info("История пуста")

# Генерация PDF
if st.button("📄 Сгенерировать отчёт (PDF)"):
    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.pdfgen import canvas
        pdf_path = 'results/report.pdf'
        c = canvas.Canvas(pdf_path, pagesize=A4)
        c.drawString(100, 800, "Отчёт по распознаванию масок")
        c.drawString(100, 780, f"Модель: {model_choice}, Подход: {approach_choice}")
        c.drawString(100, 760, f"Дата: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
        c.save()
        st.success(f"Отчёт сохранён: {pdf_path}")
    except Exception as e:
        st.error(f"Ошибка генерации PDF: {e}")