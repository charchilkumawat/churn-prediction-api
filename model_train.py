import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, recall_score, precision_score, roc_auc_score
import joblib


df=pd.read_csv("C:\\Users\\dell\\Desktop\\my_churn_db\\csv\\final_churn_data.csv")
# print(df.head(2))

lb=LabelEncoder()
df['city']=lb.fit_transform(df['city'])
df['username']=lb.fit_transform(df['username'])   
df['signup_date']=lb.fit_transform(df['signup_date'])
df['plan_type']=lb.fit_transform(df['plan_type'])
df['churn']=lb.fit_transform(df['churn'])
df['last_payment_date']=lb.fit_transform(df['last_payment_date'])

# print(df.dtypes)

x=df.drop(columns=['churn'])
y=df['churn']

print(x.isnull().sum())

from sklearn.model_selection import train_test_split
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42)

models = {
    'Logistic Regression': LogisticRegression(max_iter=1000),
    'Decision Tree': DecisionTreeClassifier(),
    'Random Forest': RandomForestClassifier(n_estimators=100)
}

results = {}
for name, model in models.items():
    model.fit(x_train, y_train)
    y_pred = model.predict(x_test)
    y_proba = model.predict_proba(x_test)[:,1]
    
    acc = accuracy_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    roc = roc_auc_score(y_test, y_proba)
    
    results[name] = {'Accuracy': acc, 'Recall': rec, 'Precision': prec, 'ROC-AUC': roc}
    
    print(f"{name} -> Accuracy: {acc:.2f}, Recall: {rec:.2f}, Precision: {prec:.2f}, ROC-AUC: {roc:.2f}")


best_model_name = max(results, key=lambda x: results[x]['ROC-AUC'])
best_model = models[best_model_name]
print(f"\nBest model: {best_model_name}")


joblib.dump(best_model, 'best_churn_model.pkl')
print("Trained model saved as 'best_churn_model.pkl'")
