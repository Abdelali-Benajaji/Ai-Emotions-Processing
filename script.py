import pandas as pd
import re
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

#STEP 1: قراءة وتنظيف البيانات
# قراءة البيانات
data = pd.read_csv("./Dataset/tweet_emotions.csv")

# نحيدو الأعمدة اللي ما محتاجينهمش
data = data[['content', 'sentiment']]

# نحذف الصفوف الفارغة
data = data.dropna()

print(data.head())

#STEP 2: تنظيف النصوص
def clean_text(text):
    text = text.lower()  # تحويل لحروف صغيرة
    text = re.sub(r'http\S+', '', text)  # حذف الروابط
    text = re.sub(r'@\w+', '', text)     # حذف mentions
    text = re.sub(r'[^a-z\s]', '', text) # حذف الرموز
    return text

data['content'] = data['content'].apply(clean_text)

#STEP 3: تحويل النص لأرقام

texts = data['content']

tokenizer = Tokenizer(num_words=10000)
tokenizer.fit_on_texts(texts)

sequences = tokenizer.texts_to_sequences(texts)

X = pad_sequences(sequences, maxlen=50)