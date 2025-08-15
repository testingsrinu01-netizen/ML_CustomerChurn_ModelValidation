from sklearn.metrics import classification_report, roc_auc_score

#Evaluating performance with metrics like accuracy, precision, recall, or ROC AUC
def evaluate_model(model, X_test, y_test):
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    print(classification_report(y_test, y_pred))
    print("ROC AUC Score:", roc_auc_score(y_test, y_prob))
