import pandas as pd
import re
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense


#STEP 1: قراءة وتنظيف البيانات
# قراءة البيانات
data = pd.read_csv("./Dataset/tweet_emotions.csv")

# نحيدو الأعمدة اللي ما محتاجينهمش
data = data[['content', 'sentiment']]

# نحذف الصفوف الفارغة
data = data.dropna()

# print(data.head())

#STEP 2: تنظيف النصوص
def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"&\w+;", "", text)
    text = re.sub(r"[^a-z\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

data['content'] = data['content'].apply(clean_text)

#STEP 3: تحويل النص لأرقام
texts = data['content']

tokenizer = Tokenizer(num_words=10000)
tokenizer.fit_on_texts(texts)

sequences = tokenizer.texts_to_sequences(texts)

X = pad_sequences(sequences, maxlen=50)

#STEP 4: تحويل المشاعر لأرقام
labels = data['sentiment']

encoder = LabelEncoder()
y = encoder.fit_transform(labels)

# print(encoder.classes_)

#STEP 5: تقسيم البيانات
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
# print(f" train data count : {len(X_train)}")
# print(f" test data count : {len(X_test)}")

#STEP 6: بناء الموديل
model = Sequential([
    Embedding(input_dim=10000, output_dim=64, input_length=50),
    LSTM(64),
    Dense(32, activation='relu'),
    Dense(len(set(y)), activation='softmax')
])

#STEP 7: إعداد + تدريب الموديل
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

model.fit(X_train, y_train, epochs=5, validation_data=(X_test, y_test))

#STEP 8: اختبار حقيقي
test = [input("Enter a tweet: ")]

seq = tokenizer.texts_to_sequences(test)
pad = pad_sequences(seq, maxlen=50)

pred = model.predict(pad)

import numpy as np
print("Prediction:", encoder.classes_[np.argmax(pred)])