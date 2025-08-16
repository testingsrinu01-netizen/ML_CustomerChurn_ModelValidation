from sklearn.metrics import classification_report, roc_auc_score
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,confusion_matrix;

#Evaluating performance with metrics like accuracy, precision, recall, or ROC AUC
def evaluate_model(model, X_test, y_test):
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    print(classification_report(y_test, y_pred))
    print("ROC AUC Score:", roc_auc_score(y_test, y_prob))

    print("####################################################")
    ##Print all metrics.
    print("Accuracy: ", accuracy_score(y_test, y_pred))
    print("Precision: ", precision_score(y_test, y_pred))
    print("Recall/Sensitivity: ", recall_score(y_test, y_pred))
    print("F1-Score: ", f1_score(y_test, y_pred))
    print("Confusion Matrix: ", confusion_matrix(y_test, y_pred))
    print("####################################################")
