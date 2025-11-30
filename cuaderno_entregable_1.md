✅ 1. CARGA DEL DATASET Y REVISIÓN INICIAL
✔ Importa librerías principales
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

✔ Carga el dataset
df = pd.read_csv("ruta/dataset.csv")

✔ Revisión inicial
df.head()
df.tail()
df.shape
df.info()
df.describe().T

✔ Duplicados
df.duplicated().sum()
df[df.duplicated(keep=False)]
df = df.drop_duplicates().reset_index(drop=True)

✅ 2. ANÁLISIS Y TRATAMIENTO DE NULOS
✔ Ver % de nulos
(df.isnull().sum() / len(df)) * 100

✔ Eliminar columnas con +50% de nulos (BMW)
cols = df.columns[df.isnull().mean() > 0.5]
df.drop(columns=cols, inplace=True)

✔ Eliminar filas con nulos en el Target
df.dropna(subset=["precio"], inplace=True)

✔ Imputación con la moda (categóricas importantes)
df["tipo_coche"].fillna(df["tipo_coche"].mode()[0], inplace=True)
df["color"].fillna(df["color"].mode()[0], inplace=True)

✔ Eliminar nulos restantes
df.dropna(inplace=True)

✅ 3. IDENTIFICACIÓN DE TIPOS DE VARIABLES
✔ Función definitiva usada en ejercicios
def identificador_tipos(df, target=[]):
    numericas, booleanas, categoricas = [], [], []
    for col in df.columns:
        if col in target:
            continue
        kind = df[col].dtype.kind
        if kind in ('i','f'):
            if df[col].nunique() == 2:
                booleanas.append(col)
            else:
                numericas.append(col)
        else:
            categoricas.append(col)
    return numericas, booleanas, categoricas

num_cols, bool_cols, cat_cols = identificador_tipos(df, target=["precio"])

✅ 4. ANÁLISIS DE VARIABLES CATEGÓRICAS
✔ Frecuencias normalizadas
df[col].value_counts(normalize=True) * 100

✔ Unificación de categorías (BMW)
df["tipo_gasolina"] = df["tipo_gasolina"].replace({
    "Diesel": "diesel",
    "hybrid_petrol": "other",
    "electro": "other"
})

✅ 5. ANÁLISIS DE VARIABLES NUMÉRICAS
✔ Histogramas automáticos
for col in num_cols:
    plt.hist(df[col], bins=50)
    plt.title(col)
    plt.show()

✔ Detectar valores imposibles
df[df["km"] < 0]
df = df[df["km"] >= 0]

✔ Transformar precio con log
df["precio_log"] = np.log1p(df["precio"])

✅ 6. AGRUPACIONES Y ESTADÍSTICOS
✔ Describe por categoría
df.groupby("tipo_gasolina")["precio"].describe()

✔ Ordenado por media
df.groupby("tipo_gasolina")["precio"].describe().sort_values(("mean"))

✔ Transform → media por categoría
df["precio_medio_gasolina"] = df.groupby("tipo_gasolina")["precio"].transform("mean")

✅ 7. CORRELACIONES Y RELACIÓN CON EL TARGET
✔ Matriz de correlación
sns.heatmap(df[num_cols].corr(), cmap="coolwarm", annot=True)

✔ Scatter plots numéricas vs target
for col in num_cols:
    sns.scatterplot(x=df[col], y=df["precio"])
    plt.show()

✔ Violin plots categóricas vs target
for col in cat_cols:
    if df[col].nunique() <= 20:
        sns.violinplot(x=col, y="precio", data=df)
        plt.show()

✅ 8. FEATURE ENGINEERING (BMV + RENFE)
✔ Crear categorías personalizadas (ej. BMW)
df["categoria"] = df["modelo"].map(diccionario_modelo).fillna("Otros")

✔ Duraciones basadas en fechas (Renfe)
df["TIEMPO_VIAJE"] = (df["FECHA_FIN"] - df["FECHA_INICIO"]) / np.timedelta64(1,'m')
df["DIF_INI_BUS"] = (df["FECHA_INICIO"] - df["FECHA_CONSULTA"]) / np.timedelta64(1,'m')

✅ 9. TRATAMIENTO AVANZADO DE VARIABLES CATEGÓRICAS
✔ One Hot Encoding general
df_encoded = pd.get_dummies(df, columns=cat_cols, drop_first=True)

✔ OneHotEncoder profesional (Notebook India)
ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
encoded = ohe.fit_transform(df[["Postal_code_5_posiciones"]])
encoded_df = pd.DataFrame(encoded, columns=ohe.get_feature_names_out())
df = pd.concat([df, encoded_df], axis=1)

✔ Label Encoding
df["col_LE"] = LabelEncoder().fit_transform(df["col"])

✔ Target Encoding
df["col_TE"] = df.groupby("col")["precio"].transform("mean")

✅ 10. NORMALIZACIÓN Y ESCALADO AVANZADO
✔ MinMaxScaler
df["precio_minmax"] = MinMaxScaler().fit_transform(df[["precio"]])

✔ StandardScaler
df["precio_standard"] = StandardScaler().fit_transform(df[["precio"]])

✔ Transformaciones de normalización
df["precio_log"] = np.log1p(df["precio"])
df["precio_raiz_cubica"] = df["precio"] ** (1/3)
df["precio_power"] = PowerTransformer().fit_transform(df[["precio"]])

✅ 11. ELIMINACIÓN DE VARIABLES ALTAMENTE CORRELACIONADAS
✔ Identificación automática (+0.8)
corr = df.corr().abs()
upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
to_drop = [col for col in upper.columns if any(upper[col] > 0.8)]
df.drop(columns=to_drop, inplace=True)

✅ 12. DIVISIÓN EN TRAIN/TEST
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

✅ 13. MODELOS USADOS EN LOS EJERCicios
✔ Decision Tree
model = DecisionTreeRegressor(max_depth=5)
model.fit(X_train, y_train)
pred = model.predict(X_test)

✔ Random Forest
forest = RandomForestRegressor(random_state=1)
forest.fit(X_train, y_train)
pred = forest.predict(X_test)

✔ Gradient Boosting
gb = GradientBoostingClassifier()
gb.fit(X_train, y_train)

✅ 14. MÉTRICAS
✔ Regresión
print(mean_absolute_error(y_test, pred))
print(r2_score(y_test, pred))

✔ Clasificación
accuracy_score(y_test, preds)
f1_score(y_test, preds)
roc_auc_score(y_test, preds)
confusion_matrix(y_test, preds)

✅ 15. VALIDACIÓN CRUZADA K-FOLD
kf = KFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_val_score(model, X, y, cv=kf, scoring="neg_mean_absolute_error")

✅ 16. EXPORTACIÓN DE RESULTADOS
✔ Excel
df.to_excel("dataset.xlsx", index=False)

✔ Pickle
df.to_pickle("dataset.pkl")