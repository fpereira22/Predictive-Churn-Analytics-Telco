import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# --- 1. Preprocesamiento y Modelado ---
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from imblearn.pipeline import Pipeline as ImbPipeline  # Pipeline especial de imblearn
from imblearn.over_sampling import SMOTE

# --- 2. Modelos ---
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

# --- 3. Métricas de Evaluación ---
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix

print("--- Iniciando Proyecto 2: Predicción de Fuga de Clientes (Churn) ---")
local_file_path = "Telco-Customer-Churn.csv" 

try:
    df = pd.read_csv(local_file_path)
    print("\nDatos cargados exitosamente desde el archivo local.")
except FileNotFoundError:
    print(f"ERROR: No se encontró el archivo '{local_file_path}'.")
    print("Por favor, asegúrate de haberlo descargado y guardado en la misma carpeta que main.py.")
    exit()
except Exception as e:
    print(f"Error al cargar los datos: {e}")
    exit()

print("\n--- 1.1 Vistazo Inicial (Primeras 5 filas) ---")
print(df.head())

print("\n--- 1.2 Información General del DataFrame ---")
df.info()

df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df['TotalCharges'] = df['TotalCharges'].fillna(df['TotalCharges'].median())
df['Churn'] = df['Churn'].apply(lambda x: 1 if x == 'Yes' else 0)
df = df.drop('customerID', axis=1)

print("\n--- 1.3 Análisis del Desbalance de Clases ---")
churn_distribution = df['Churn'].value_counts(normalize=True) * 100
print(churn_distribution)

plt.figure(figsize=(7, 4))
sns.countplot(x='Churn', data=df)
plt.title('Distribución de Clases (0 = No Churn, 1 = Churn)')
plt.ylabel('Cantidad de Clientes')
plt.xlabel('Churn')
plt.savefig('churn_distribution.png')
print("\nGráfico de distribución de clases guardado en 'churn_distribution.png'")
plt.clf()

X = df.drop('Churn', axis=1)
y = df['Churn']

numeric_features = ['tenure', 'MonthlyCharges', 'TotalCharges']
categorical_features = [col for col in X.columns if col not in numeric_features]

print(f"\nFeatures numéricos: {numeric_features}")
print(f"Features categóricos: {categorical_features}")

numeric_transformer = Pipeline(steps=[
    ('scaler', StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
        ('cat', categorical_transformer, categorical_features)
    ])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\nDatos divididos: {len(X_train)} para entrenar, {len(X_test)} para probar.")

models = {
    "Regresión Logística": LogisticRegression(solver='liblinear', random_state=42),
    "Random Forest": RandomForestClassifier(random_state=42),
    "XGBoost": XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)
}

results = {}

print("\n--- Iniciando Entrenamiento y Evaluación de Modelos ---")

for model_name, model in models.items():
    
    print(f"\n--- Entrenando: {model_name} ---")

    pipeline = ImbPipeline(steps=[
        ('preprocessor', preprocessor),
        ('smote', SMOTE(random_state=42)),
        ('classifier', model)
    ])
    
    pipeline.fit(X_train, y_train)
   
    y_pred = pipeline.predict(X_test)
    y_pred_proba = pipeline.predict_proba(X_test)[:, 1]

    print(f"Resultados de Evaluación para {model_name}:")
    
    report = classification_report(y_test, y_pred)
    print(report)
    
    auc = roc_auc_score(y_test, y_pred_proba)
    print(f"AUC-ROC: {auc:.4f}")
    
    results[model_name] = {
        'AUC-ROC': auc,
        'Recall (Clase 1)': float(classification_report(y_test, y_pred, output_dict=True)['1']['recall']),
        'Precision (Clase 1)': float(classification_report(y_test, y_pred, output_dict=True)['1']['precision'])
    }
    
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(7, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['No Churn', 'Churn'], 
                yticklabels=['No Churn', 'Churn'])
    plt.title(f'Matriz de Confusión - {model_name}')
    plt.ylabel('Etiqueta Verdadera')
    plt.xlabel('Etiqueta Predicha')
    plot_filename = f'confusion_matrix_{model_name.replace(" ", "_")}.png'
    plt.savefig(plot_filename)
    print(f"Matriz de confusión guardada en '{plot_filename}'")
    plt.clf()

print("\n--- Resumen de la Comparación de Modelos ---")

results_df = pd.DataFrame(results).T
results_df = results_df.sort_values(by='Recall (Clase 1)', ascending=False)

print(results_df)

print("\n--- Interpretación ---")
print("El objetivo principal en 'churn' suele ser maximizar el 'Recall (Clase 1)'.")
print("Esto significa 'atrapar' al mayor número posible de clientes que SÍ se iban a ir,")
print("incluso si eso significa clasificar incorrectamente a algunos que no se iban (falsos positivos).")
print(f"\nEl mejor modelo según este criterio es: {results_df.index[0]}")

print("\n--- Proyecto Finalizado ---")