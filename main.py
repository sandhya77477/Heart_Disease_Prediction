from sys import exec_prefix

import numpy as np
import pandas as pd
import sklearn
import sys

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, classification_report , accuracy_score
#from sklearn.neighbors import KNeighborsClassifier
# from sklearn.metrics import accuracy_score,confusion_matrix,classification_report
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings("ignore")
import pickle

class Logistic_Regression:
    def __init__(self, path):
        try:
            self.path = path
            self.df = pd.read_csv(self.path)
            self.df = self.df.dropna()
            self.df['Gender']=self.df['Gender'].map({'Male':1,'Female':0})
            self.df['education'] = self.df['education'].map({'postgraduate':0,'primaryschool':1,'uneducated':2,'graduate':3}).astype(int)
            self.df['prevalentStroke'] = self.df['prevalentStroke'].map({'no':0,'yes':1})
            self.df['Heart_ stroke'] = self.df['Heart_ stroke'].map({'No':0,'yes':1})
            print(self.df)

            self.X = self.df.iloc[ : , : -1]
            self.y = self.df.iloc[ : ,-1]
            self.X_train , self.X_test , self.y_train , self.y_test = train_test_split(self.X , self.y , test_size = 0.2 , random_state = 42)

            print(self.X_train.shape)
            print(self.X_test.shape)
            print(self.y_train.shape)
            print(self.y_test.shape)

        except Exception as e:
            er_type,er_msg,er_lineno = sys.exc_info()
            print(f'Error is from : {er_lineno.tb_lineno} : due to : {er_type} : Reason : {er_msg}')


    def training(self):
        try:
            self.reg = LogisticRegression()
            self.reg.fit(self.X_train, self.y_train)
            # Train Performance

            sat_ans = self.reg.predict(self.X_train)
            print(f"Confusion Matrix : \n  {confusion_matrix(self.y_train , sat_ans)}")
            print(f"Training Accuracy : \n  {accuracy_score(self.y_train , sat_ans)}")
            print(f"Classification Report : \n  {classification_report(self.y_train , sat_ans)}")

        except Exception as e:
            er_type,er_msg,er_lineno = sys.exc_info()
            print(f'Error is from : {er_lineno.tb_lineno} : due to : {er_type} : Reason : {er_msg}')

    def testing(self):
        try:
            sun_ans = self.reg.predict(self.X_test)
            print(f"Confusion Matrix : \n  {confusion_matrix(self.y_test, sun_ans)}")
            print(f"Testing Accuracy : \n  {accuracy_score(self.y_test, sun_ans)}")
            print(f"Classification Report : \n  {classification_report(self.y_test, sun_ans)}")

        except Exception as e:
            er_type,er_msg,er_lineno = sys.exc_info()
            print(f'Error is from : {er_lineno.tb_lineno} : due to : {er_type} : Reason : {er_msg}')

    def sample_Data(self):
        try:
            Gender = 0
            age = 46
            education = 1
            currentSmoker = 0
            cigsPerDay = 0
            BPMeds = 0
            prevalentStroke = 0
            prevalentHyp = 0
            diabetes = 0
            totChol = 250
            sysBP = 121
            diaBP = 81
            BMI = 28.73
            heartRate = 95
            glucose = 76
            result = self.reg.predict([[Gender,age,education,currentSmoker,cigsPerDay,BPMeds,prevalentStroke,prevalentHyp,diabetes,totChol,sysBP,diaBP,BMI,heartRate,glucose]])[0]
            if result == 0:
                print(f"Prediction: Negative - No Heart Disease Rick Detected")
            else:
                print(f"Prediction: Positive - No Heart Disease Rick Detected")

        except Exception as e:
            er_type, er_msg, er_lineno = sys.exc_info()
            print(f'Error is from : {er_lineno.tb_lineno} : due to : {er_type} : Reason : {er_msg}')

    def save_model(self):
        try:
            with open ('Logistic Regression.pkl','wb') as f:
                pickle.dump(self.reg, f)

            # Load and test

            with open ('Logistic Regression.pkl','rb') as t:
                model = pickle.load(t)
            Gender = 0
            age = 46
            education = 1
            currentSmoker = 0
            cigsPerDay = 0
            BPMeds = 0
            prevalentStroke = 0
            prevalentHyp = 0
            diabetes = 0
            totChol = 250
            sysBP = 121
            diaBP = 81
            BMI = 28.73
            heartRate = 95
            glucose = 76
            result = self.reg.predict([[Gender, age, education, currentSmoker, cigsPerDay, BPMeds, prevalentStroke,
                                    prevalentHyp, diabetes, totChol, sysBP, diaBP, BMI, heartRate, glucose]])[0]

            if result == 0:
                print(f"Prediction: Negative - No Heart Disease Rick Detected")
            else:
                print(f"Prediction: Positive - No Heart Disease Rick Detected")

        except Exception as e:
            er_type, er_msg, er_lineno = sys.exc_info()
            print(f'Error is from : {er_lineno.tb_lineno} : due to : {er_type} : Reason : {er_msg}')

if __name__ == '__main__':
    try:
        dataset_path = "C:\\Users\\SANDHYA\\PycharmProjects\\Heart-Disease-Prediction\\heart_disease.csv"
        anil = Logistic_Regression(dataset_path)
        anil.training()
        anil.testing()
        anil.sample_Data()
        anil.save_model()

    except Exception as e:
        er_type,er_msg,er_lineno = sys.exc_info()
        print(f'Error is from : {er_lineno.tb_lineno} : due to : {er_type} : Reason : {er_msg}')




