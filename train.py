import pandas as pd
import string
import pickle

#Load Data
df=pd.read_csv("Data/spam.csv",encoding='latin-1')[['v1','v2']]
df.columns=['label','message']
print(df)

#clean text

def clean_text(text):
    text=text.lower()
    text="".join([char for char in text if char not in string.punctuation])
    return text

df['message']=df['message'].apply(clean_text)
print(df)

#convert text to numbers
from sklearn.feature_extraction.text import TfidfVectorizer
vectorizer=TfidfVectorizer()
x=vectorizer.fit_transform(df['message'])
y=df['label']

#train model

from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
x_train,x_test,y_train,y_test= train_test_split(x,y,test_size=0.2)
model=MultinomialNB()
model.fit(x_train,y_train)

#Accuracy

from sklearn.metrics import accuracy_score
y_pred=model.predict(x_test)
print("Accuracy:", accuracy_score(y_test,y_pred))

#save the model

with open("model.pkl","wb") as f:
    pickle.dump(model,f)

with open("vectorizer.pkl","wb") as f:
    pickle.dump(vectorizer,f)







