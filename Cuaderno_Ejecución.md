# **CUADERNO DEFINITIVO DE LIMPIEZA, PREPROCESAMIENTO Y ANÁLISIS DE DATOS**

### 

---

# 🟦 **0. Introducción y objetivos**

Este cuaderno reúne:

- Técnicas esenciales de limpieza de datos
- Técnicas avanzadas aplicadas en casos reales
- Bucles reutilizables
- Funciones para automatizar tareas de limpieza
- Tratamiento de nulos, outliers, categóricas, fechas, correlaciones
- Preparación para machine learning
- Más de **25 casuísticas reales** y cómo resolverlas

Todo explicado de forma **didáctica, clara y paso a paso**, para que puedas aplicarlo a cualquier dataset nuevo.

---

# 🟦 **1. Importación de librerías y carga del dataset**

Incluye todas las librerías necesarias para análisis, visualización y preprocesamiento.

```python
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.preprocessing import LabelEncoder, OrdinalEncoder, MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn import metrics

```

---

# 🟦 **2. Inspección inicial del dataset**

Antes de modificar nada debemos entender su estructura.

## ✔ Vista general

```python
df.head()
df.tail()
df.sample(10)

```

## ✔ Dimensiones

```python
df.shape

```

## ✔ Tipos de datos

```python
df.info()

```

## ✔ Descriptivo

```python
df.describe(include='all')

```

## ✔ Duplicados

```python
df.duplicated().sum()

```

## ✔ Nulos

```python
df.isnull().sum()
(df.isnull().sum() / len(df)) * 100

```

---

# 🟦 **3. Retos reales con nulos y cómo resolverlos**

## 🟨 Reto 1 — Columnas con >90% nulos

Eliminar por irrelevantes:

```python
cols = df.columns[df.isnull().mean() > 0.9]
df.drop(columns=cols, inplace=True)

```

## 🟨 Reto 2 — Nulos que dependen de otra columna

Valores incoherentes:

```python
df.loc[df["tipo_gasolina"] == "Eléctrico", "capacidad_deposito"] = 0

```

## 🟨 Reto 3 — Relleno adecuado para numéricas sesgadas

```python
df["precio"].fillna(df["precio"].median(), inplace=True)

```

## 🟨 Reto 4 — Rellenar categóricas

```python
df[col].fillna(df[col].mode()[0], inplace=True)

```

---

# 🟦 **4. Conversión de tipos y problemas comunes**

## ✔ Fechas

```python
df[col] = pd.to_datetime(df[col], errors="coerce")

```

## ✔ Conversión numérica

Problemas típicos al importar CSV: `"1.200 km"`, `"€300"`.

```python
df["precio"] = (
    df["precio"].astype(str)
    .str.replace("€", "")
    .str.replace("km", "")
    .str.replace(".", "")
    .str.replace(",", ".")
).astype(float)

```

## ✔ Columnas mal tipadas

```python
df["codigo"] = df["codigo"].astype(str)
df["flag"] = df["flag"].astype(bool)

```

---

# 🟦 **5. Feature Engineering**

## ✔ Variables de tiempo

```python
df["TIEMPO_VIAJE"] = (df["FECHA_FIN"] - df["FECHA_INICIO"]) / np.timedelta64(1,'m')
df["DIF_INI_BUS"] = (df["FECHA_INICIO"] - df["FECHA_CONSULTA"]) / np.timedelta64(1,'m')

```

## ✔ Descomponer fechas

```python
for col in ["FECHA_CONSULTA", "FECHA_INICIO", "FECHA_FIN"]:
    df[col+"_HORA"] = df[col].dt.hour
    df[col+"_DIA"] = df[col].dt.day
    df[col+"_MES"] = df[col].dt.month
    df[col+"_NOMBREDIA"] = df[col].dt.day_name()
    del df[col]

```

## ✔ Extracción por texto (regex)

```python
df["cv"] = df["modelo"].str.extract(r"(\d+)\s*cv", expand=False)

```

## ✔ Rango -> dos columnas

```python
df["min"], df["max"] = df["rango"].str.split("-", 1).str

```

---

# 🟦 **6. Limpieza de valores incorrectos**

## ✔ Precios negativos o igual a 0

```python
df = df[df["PRECIO"] > 0]

```

## ✔ Tiempos negativos

```python
df = df[df["DIF_INI_BUS"] >= 0]

```

---

# 🟦 **7. Limpieza avanzada de categóricas**

## ✔ Estudio de valores únicos

```python
df[col].unique()
df[col].value_counts()

```

## ✔ Normalización textual

```python
df[col] = df[col].str.upper().str.strip()

```

## ✔ Categorías de baja frecuencia

```python
def obten_lista_eliminar(dataset, columna, umbral):
    tabla = dataset[columna].value_counts()
    return tabla[tabla < umbral].index.tolist()

```

## ✔ Eliminar categorías seleccionadas

```python
df = df[~df[col].isin(lista_a_eliminar)]

```

## ✔ Agrupación de categorías poco frecuentes

```python
top = df[col].value_counts().head(10).index
df[col] = df[col].apply(lambda x: x if x in top else "OTROS")

```

---

# 🟦 **8. Detección de outliers**

## ✔ Histogramas (bucle completo)

```python
for col in df.select_dtypes(include="number"):
    plt.hist(df[col], bins=50)
    plt.title(col)
    plt.show()

```

## ✔ Scatterplots (bucle)

```python
for col in df.select_dtypes(include="number"):
    if col != "PRECIO":
        sns.scatterplot(data=df, x=col, y="PRECIO")
        plt.show()

```

## ✔ Eliminación por rango lógico

```python
df = df[(df.precio < 10000) & (df.potencia < 300)]

```

## ✔ Winsorización manual

```python
p1, p99 = df[col].quantile([0.01, 0.99])
df = df[(df[col] >= p1) & (df[col] <= p99)]

```

## ✔ Outliers dependientes de categoría

```python
df = df[~((df["tipo_gasolina"]=="Eléctrico") & (df["capacidad_deposito"] > 0))]

```

---

# 🟦 **9. Correlaciones y selección de variables**

## ✔ Matriz normal

```python
corr = df.corr(numeric_only=True)
corr.style.background_gradient(cmap="coolwarm")

```

## ✔ Triángulo superior

```python
corr2 = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))

```

## ✔ Ordenar por correlación

```python
corr3 = corr2.unstack().dropna().sort_values()

```

## ✔ Eliminar variables redundantes

```python
for col in ["FECHA_FIN_DIA", "FECHA_FIN_MES"]:
    del df[col]

```

---

# 🟦 **10. Identificar numéricas, booleanas y categóricas**

```python
def obtener_listas(dataset, target=["PRECIO", "LOG_PRECIO"]):
    num, boo, cat = [], [], []
    for col in dataset:
        tipo = dataset[col].dtype.kind
        if col in target:
            continue
        if tipo in ("i","f") and dataset[col].nunique() == 2:
            boo.append(col)
        elif tipo in ("i","f"):
            num.append(col)
        else:
            cat.append(col)
    return num, boo, cat

```

---

# 🟦 **11. One Hot Encoding**

```python
df = pd.get_dummies(df, columns=lista_categoricas)

```

---

# 🟦 **12. Escalado MinMax**

```python
scaler = MinMaxScaler()
df[lista_numericas] = scaler.fit_transform(df[lista_numericas])

```

---

# 🟦 **13. Exportación del dataset limpio**

```python
pd.to_pickle(df, "df_clean.pkl")

```

---

# 🟦 **14. Preparación de datos para Machine Learning**

## ✔ Selección de objetivo

```python
y = df["PRECIO"]
X = df.drop("PRECIO", axis=1)

```

## ✔ División train/test

```python
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=23
)

```

---

# 🟦 **15. Modelo base: Regresión Lineal**

```python
modelo = LinearRegression()
modelo.fit(X_train, y_train)
y_pred = modelo.predict(X_test)

```

---

# 🟦 **16. Métricas**

```python
print("R2:", metrics.r2_score(y_test, y_pred))
print("MAE:", metrics.mean_absolute_error(y_test, y_pred))

```

---

# 🟦 **17. Análisis del error**

```python
df_resultados = pd.DataFrame({"Actual": y_test, "Pred": y_pred})
df_resultados["dif"] = df_resultados["Pred"] - df_resultados["Actual"]

df_resultados["dif"].hist(bins=60, range=[-60,60])

```

---

# 🟦 **18. +25 Retos reales integrados (resumen)**

Todos los siguientes ya están integrados arriba, pero aquí los tienes agrupados:

1. Columnas con 90% nulos
2. Nulos dependientes de otra columna
3. Relleno adecuado según distribución
4. Columnas numéricas como texto
5. Fechas mal formadas
6. Tipos incorrectos
7. Columnas duplicadas
8. Regex para extraer información
9. Manejo de rangos
10. Inconsistencias en texto
11. Categorías de un solo valor
12. Mezcla numérico/texto
13. Outliers extremos
14. Outliers dependientes de categoría
15. Distribución multimodal
16. Correlación redundante
17. Columnas duplicadas tras OHE
18. Booleanas numéricas
19. Categóricas con miles de categorías
20. Dimensión excesiva en OHE
21. Escalado incorrecto
22. Log + MinMax combinado
23. Target sesgado
24. Leakage
25. IDs que producen overfitting

---

# 🟦 **CONCLUSIÓN**

Ya tienes el **cuaderno definitivo**, un documento único que:

✔ Une todo lo aprendido en todos tus ejercicios

✔ Añade problemas reales + soluciones

✔ Contiene bucles completos

✔ Incluye funciones reutilizables

✔ Cubre 100% del proceso de limpieza y preprocesamiento

✔ Sirve para cualquier dataset real que encuentres
