import re
import pandas as pd
import nltk
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from flask import Flask, request, jsonify, send_from_directory

# تحميل قائمة الكلمات الشائعة (عربي + إنجليزي)
nltk.download('stopwords')
arabic_stopwords  = set(stopwords.words("arabic"))
english_stopwords = set(stopwords.words("english"))


# ════════════════════════════════════════════════
#  المشروع الأول: الشات بوت الأكاديمي (عربي)
# ════════════════════════════════════════════════

# تحميل البيانات
questions_df = pd.read_excel("Dataset_for_chatbot_mine.xlsx")
answers_df   = pd.read_excel("Dataset for chatbot (Answers)__mine.xlsx", header=None)
answers_df.columns = ['Class', 'Answer']

# تنظيف النص العربي
def clean_arabic(text):
    text = re.sub(r'[إأآا]', 'ا', text)
    text = re.sub(r'ة', 'ه', text)
    text = re.sub(r'ى', 'ي', text)
    text = re.sub(r'[^\w\s]', '', text)
    text = re.sub(r'\d+', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def remove_arabic_stopwords(text):
    words = text.split()
    words = [w for w in words if w not in arabic_stopwords]
    return ' '.join(words)

# تجهيز البيانات وتدريب الموديل
questions_df['clean'] = questions_df['Questions'].apply(clean_arabic)
questions_df['clean'] = questions_df['clean'].apply(remove_arabic_stopwords)

chatbot_tfidf = TfidfVectorizer()
X_chatbot     = chatbot_tfidf.fit_transform(questions_df['clean'])

chatbot_model = KNeighborsClassifier()
chatbot_model.fit(X_chatbot, questions_df['Class'])

# دالة الشات بوت
def get_chatbot_answer(question):
    cleaned    = clean_arabic(question)
    cleaned    = remove_arabic_stopwords(cleaned)
    vectorized = chatbot_tfidf.transform([cleaned])
    predicted  = chatbot_model.predict(vectorized)[0]
    answer     = answers_df[answers_df['Class'] == predicted]['Answer'].values[0]
    return answer


# ════════════════════════════════════════════════
#  المشروع الثاني: تحليل المشاعر (إنجليزي)
# ════════════════════════════════════════════════

# تحميل البيانات المقصوصة (10 آلاف)
sentiment_df = pd.read_csv("sentiment_data_10k.csv")
sentiment_df = sentiment_df.dropna(subset=['text'])

# تنظيف النص الإنجليزي
def clean_english(text):
    text = text.lower()
    text = re.sub(r'http\S+', '', text)
    text = re.sub(r'@\w+', '', text)
    text = re.sub(r'#\w+', '', text)
    text = re.sub(r'[^\w\s]', '', text)
    text = re.sub(r'\d+', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def remove_english_stopwords(text):
    words = text.split()
    words = [w for w in words if w not in english_stopwords]
    return ' '.join(words)

# تجهيز البيانات وتدريب الموديل
sentiment_df['clean'] = sentiment_df['text'].apply(clean_english)
sentiment_df['clean'] = sentiment_df['clean'].apply(remove_english_stopwords)

sentiment_bow = CountVectorizer()
X_sentiment   = sentiment_bow.fit_transform(sentiment_df['clean'])

sentiment_model = RandomForestClassifier()
sentiment_model.fit(X_sentiment, sentiment_df['label'])

# دالة تحليل المشاعر
def get_sentiment(text):
    cleaned    = clean_english(text)
    cleaned    = remove_english_stopwords(cleaned)
    vectorized = sentiment_bow.transform([cleaned])
    predicted  = sentiment_model.predict(vectorized)[0]
    return predicted


# ════════════════════════════════════════════════
#  الخادم (Flask)
# ════════════════════════════════════════════════

app = Flask(__name__)

@app.route('/')
def home():
    return send_from_directory('.', 'index.html')

@app.route('/chat', methods=['POST'])
def chat():
    question = request.get_json().get('question', '')
    if not question:
        return jsonify({'answer': 'الرجاء إدخال سؤال.'})
    return jsonify({'answer': get_chatbot_answer(question)})

@app.route('/sentiment', methods=['POST'])
def sentiment():
    text = request.get_json().get('text', '')
    if not text:
        return jsonify({'result': 'Please enter some text.'})
    return jsonify({'result': get_sentiment(text)})

if __name__ == '__main__':
    app.run(debug=False)
