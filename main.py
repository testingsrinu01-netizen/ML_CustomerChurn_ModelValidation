from src.data_loader import load_data
from src.preprocessing import preprocess
from src.model import train_model, save_model
from src.evaluate import evaluate_model

if __name__ == "__main__":
    df = load_data("data/WA_Fn-UseC_-Telco-Customer-Churn.csv")
    df = preprocess(df)
    model, X_test, y_test = train_model(df)
    evaluate_model(model, X_test, y_test)
    save_model(model, "churn_model.pkl")
