import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, classification_report
import os

CSV_FILENAME = "Renewable_Energy_Data.csv"   
EXCEL_OUTPUT_DATASET = "dataset.xlsx"
EXCEL_OUTPUT_METRICS = "metrics_results.xlsx"
RANDOM_STATE = 42

def load_data(path):
    print("Carregando dataset:", path)
    df = pd.read_csv(path)
    print("Shape:", df.shape)
    return df

def encode_target(df, target_col="Energy_Class"):
    print("Encoding target:", target_col)
    le = LabelEncoder()
    df[target_col + "_enc"] = le.fit_transform(df[target_col].astype(str))
    classes = dict(enumerate(le.classes_))
    print("Classes encoding:", classes)
    return df, le, classes

def correlation_matrix(df, include_cols=None):
    print("Calculando matriz de correlação...")
    if include_cols is None:
        corr = df.corr()
    else:
        corr = df[include_cols].corr()
    return corr

def select_features_by_corr(corr_matrix, target_col="Energy_Class_enc", threshold=0.25):
    # seleção simples: pega features com |corr| >= threshold com a target
    if target_col not in corr_matrix.columns:
        raise ValueError(f"{target_col} não está na matriz de correlação")
    corr_with_target = corr_matrix[target_col].drop(labels=[target_col], errors='ignore')
    selected = corr_with_target[ corr_with_target.abs() >= threshold ].index.tolist()
    print(f"Features com |corr| >= {threshold} com {target_col}: {selected}")
    # se nenhum passar, pega top 5 por valor absoluto
    if len(selected) == 0:
        selected = corr_with_target.abs().sort_values(ascending=False).head(5).index.tolist()
        print("Nenhuma feature passou do threshold; selecionando top 5:", selected)
    return selected, corr_with_target

def train_and_eval(X, y, test_size, random_state=RANDOM_STATE):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    # Modelo linear conhecido: LogisticRegression (decision boundary linear)
    model = LogisticRegression(max_iter=1000, solver='lbfgs', multi_class='auto', random_state=random_state)
    model.fit(X_train_s, y_train)
    y_pred = model.predict(X_test_s)
    cm = confusion_matrix(y_test, y_pred)
    acc = accuracy_score(y_test, y_pred)
    prec_macro = precision_score(y_test, y_pred, average='macro', zero_division=0)
    recall_macro = recall_score(y_test, y_pred, average='macro', zero_division=0)
    report = classification_report(y_test, y_pred, zero_division=0)
    return {
        "model": model,
        "scaler": scaler,
        "confusion_matrix": cm,
        "accuracy": acc,
        "precision_macro": prec_macro,
        "recall_macro": recall_macro,
        "report": report,
        "y_test": y_test,
        "y_pred": y_pred
    }

def results_to_excel(df, corr, selected_features, classes_map, results_dict, out_file_metrics=EXCEL_OUTPUT_METRICS):
    # Salva várias abas num excel
    with pd.ExcelWriter(out_file_metrics, engine='openpyxl') as writer:
        df.to_excel(writer, sheet_name="dataset_head", index=False)  # só por referência
        corr.to_excel(writer, sheet_name="correlation_matrix")
        pd.DataFrame({"selected_features": selected_features}).to_excel(writer, sheet_name="selected_features", index=False)
        # classes map
        pd.DataFrame(list(classes_map.items()), columns=["label_code", "label_name"]).to_excel(writer, sheet_name="classes_map", index=False)
        # resultados: cada cenário em uma aba
        for scenario_name, res in results_dict.items():
            cm = res["confusion_matrix"]
            cm_df = pd.DataFrame(cm)
            cm_df.to_excel(writer, sheet_name=f"{scenario_name}_confusion", index=True, header=True)
            metrics_df = pd.DataFrame([{
                "accuracy": res["accuracy"],
                "precision_macro": res["precision_macro"],
                "recall_macro": res["recall_macro"]
            }])
            metrics_df.to_excel(writer, sheet_name=f"{scenario_name}_metrics", index=False)
            # classification report
            rep_lines = res["report"].splitlines()
            rep_df = pd.DataFrame({"classification_report": rep_lines})
            rep_df.to_excel(writer, sheet_name=f"{scenario_name}_report", index=False)

    print("Saved metrics to", out_file_metrics)

def main():
    if not os.path.exists(CSV_FILENAME):
        raise FileNotFoundError(f"{CSV_FILENAME} não encontrado. Baixe o CSV do Kaggle e coloque-o aqui.")
    df = load_data(CSV_FILENAME)

    # --- 1) encoding do target
    df, le, classes_map = encode_target(df, target_col="Energy_Class")

    # --- 1c) matriz de correlação incluindo Energy_Class_enc
    # selecionamos apenas colunas numéricas para a correlação
    numeric_df = df.select_dtypes(include=[np.number]).copy()
    corr = correlation_matrix(numeric_df)

    # --- 1d) seleção simples de features baseada em correlação com a target
    selected_features, corr_with_target = select_features_by_corr(corr, target_col="Energy_Class_enc", threshold=0.25)

    # Se quiser usar todas as features numéricas, descomente:
    # selected_features = [c for c in numeric_df.columns if c != "Energy_Class_enc"]

    # --- 2) definição do modelo e treinamentos em 2 cenários
    X = numeric_df[selected_features]
    y = numeric_df["Energy_Class_enc"]

    scenarios = {"test_40pct": 0.40, "test_15pct": 0.15}
    results = {}
    for name, ts in scenarios.items():
        print(f"\nTreinando cenário {name} com test_size={ts}")
        res = train_and_eval(X, y, test_size=ts)
        print(f"Accuracy ({name}): {res['accuracy']:.4f}")
        print("Classification report:\n", res['report'])
        results[name] = res

    # --- 4) salvar dataset em xlsx e resultados
    df.to_excel(EXCEL_OUTPUT_DATASET, index=False)
    print("Saved dataset to", EXCEL_OUTPUT_DATASET)

    results_to_excel(df, corr, selected_features, classes_map, results, out_file_metrics=EXCEL_OUTPUT_METRICS)

if __name__ == "__main__":
    main()
