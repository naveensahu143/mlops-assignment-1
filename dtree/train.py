import argparse
from src.misc import load_data, preprocess, train_model, evaluate_model, save_model
from sklearn.tree import DecisionTreeRegressor

def main(args):
    df = load_data()
    X_train, X_test, y_train, y_test, scaler = preprocess(df, test_size=args.test_size, random_state=args.seed)
    model = DecisionTreeRegressor(random_state=args.seed, max_depth=args.max_depth)
    model = train_model(model, X_train, y_train)
    mse, preds = evaluate_model(model, X_test, y_test)
    print(f"DecisionTreeRegressor — MSE on test set: {mse:.6f}")
    save_model(model, path=args.out_model)
    if scaler is not None:
        from joblib import dump
        dump(scaler, args.out_scaler)
        print(f"Saved scaler to {args.out_scaler}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-depth", type=int, default=None)
    parser.add_argument("--out-model", type=str, default="dtree/dtree_model.joblib")
    parser.add_argument("--out-scaler", type=str, default="dtree/dtree_scaler.joblib")
    args = parser.parse_args()
    main(args)
