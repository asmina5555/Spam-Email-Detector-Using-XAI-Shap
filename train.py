import pandas as pd
import xgboost as xgb
import shap
import pickle
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from feature_extraction import extract_features

# loads dataset in the project file. dataset can be downloaded from kaggle
df = pd.read_csv('phishing_emails.csv') 

# extract features 
X = extract_features(df)
y = df['label'] # 1 = Phishing, 0 = Legitimate

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# train model using xgb classifier
model = xgb.XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.1, random_state=42)
model.fit(X_train, y_train)

print(classification_report(y_test, model.predict(X_test)))

# shap explainer
explainer = shap.Explainer(model.predict_proba, X_train)

# save the model as pkl file which can be loaded later
with open('phishing_model.pkl', 'wb') as f:
    pickle.dump(model, f)
    
with open('shap_explainer.pkl', 'wb') as f:
    pickle.dump(explainer, f)
