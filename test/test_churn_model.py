import pandas as pd
import joblib
from sklearn.preprocessing import LabelEncoder


model = joblib.load(r'C:\Users\dell\Desktop\my_churn_db\best_churn_model.pkl')

sample_data = pd.read_csv(r'C:\Users\dell\Desktop\my_churn_db\csv\final_churn_data.csv')


features_used = model.feature_names_in_
X_test = sample_data[features_used].copy()


categorical_cols = ['username', 'city', 'signup_date', 'plan_type', 'last_payment_date']

from sklearn.preprocessing import LabelEncoder

le_username = LabelEncoder()
X_test['username'] = le_username.fit_transform(X_test['username'])

le_city = LabelEncoder()
X_test['city'] = le_city.fit_transform(X_test['city'])

le_signup_date = LabelEncoder()
X_test['signup_date'] = le_signup_date.fit_transform(X_test['signup_date'])

le_plan_type = LabelEncoder()
X_test['plan_type'] = le_plan_type.fit_transform(X_test['plan_type'])

le_last_payment_date = LabelEncoder()
X_test['last_payment_date'] = le_last_payment_date.fit_transform(X_test['last_payment_date'])


def test_prediction_shape():
    y_pred = model.predict(X_test)
    assert y_pred.shape[0] == X_test.shape[0]


def test_prediction_values():
    y_pred = model.predict(X_test)
    assert all([p in [0,1] for p in y_pred])
