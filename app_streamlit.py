import streamlit as st
import joblib
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import numpy as np

# --- 1. НАСТРОЙКА NLTK И ФУНКЦИИ ОЧИСТКИ ТЕКСТА ---

# Инициализация инструментов для предобработки
lemmatizer = WordNetLemmatizer()
try:
    stop_words = set(stopwords.words('english'))
except:
    stop_words = set() 

def clean_text(text):
    """
    Функция для очистки и лемматизации текста,
    идентичная той, что использовалась при обучении.
    """
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)
    text = text.lower()
    words = text.split()
    words = [lemmatizer.lemmatize(word) for word in words if word not in stop_words and len(word) > 1]
    return " ".join(words)

# --- 2. ЗАГРУЗКА МОДЕЛИ С КЕШИРОВАНИЕМ ---

@st.cache_resource
def load_resources():
    """Загружает модель и векторизатор."""
    try:
        model = joblib.load('best_spam_classifier_ml.pkl')
        vectorizer = joblib.load('tfidf_vectorizer.pkl')
        return model, vectorizer
    except Exception as e:
        st.error(f"Ошибка при загрузке ресурсов. Проверьте, сохранены ли файлы .pkl. Ошибка: {e}")
        return None, None

MODEL, VECTORIZER = load_resources()

# --- 3. ИНТЕРФЕЙС STREAMLIT ---

st.set_page_config(page_title="Классификатор Спама SMS", layout="centered")

st.title("✉️ Классификатор Спама SMS")
st.markdown("##### Модель: SVC (F1-Score: 0.9136) на основе TF-IDF")

# Поле для ввода текста
user_input = st.text_area(
    "Введите SMS-сообщение для классификации:",
    placeholder="Например: WINNER! Call 0800... or Hey, call me later.",
    height=150
)

# Кнопка для запуска классификации
if st.button("Классифицировать сообщение"):
    if user_input and MODEL and VECTORIZER:
        try:
            # 1. Предобработка
            cleaned_message = clean_text(user_input)
            
            # 2. Векторизация (используем .transform)
            X_transformed = VECTORIZER.transform([cleaned_message])
            
            # 3. Предсказание
            prediction = MODEL.predict(X_transformed)[0]
            probability = MODEL.predict_proba(X_transformed)[0] 
            
            # 4. Форматирование результата
            spam_proba = probability[1] * 100
            
            st.markdown("---")
            
            if prediction == 1:
                st.error(f"## ⚠️ SPAM (Спам)")
                st.markdown(f"**Вероятность спама: ** `{spam_proba:.2f}%`")
                st.warning("Будьте осторожны, это сообщение, вероятно, является нежелательным.")
            else:
                st.success(f"## 👍 HAM (Не спам)")
                st.markdown(f"**Вероятность спама: ** `{spam_proba:.2f}%`")
                st.info("Это обычное (легитимное) сообщение.")
                
        except Exception as e:
            st.exception(e)
            st.error("Произошла ошибка при обработке сообщения.")
    elif not user_input:
        st.warning("Пожалуйста, введите текст сообщения для классификации.")

st.markdown("---")
st.caption("Проект по машинному обучению: классификация SMS.")
