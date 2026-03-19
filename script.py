import pandas as pd

# قراءة البيانات
data = pd.read_csv("Dataset/dataset.csv")

# نحيدو الأعمدة اللي ما محتاجينهمش
data = data[['content', 'sentiment']]

# نحذف الصفوف الفارغة
data = data.dropna()

print(data.head())