🟩 1. Preprocesamiento de variables categóricas — repaso y matices nuevos
1.1 Técnicas comentadas

One-Hot Encoding (OHE): crea una columna binaria por cada categoría. Ideal cuando las categorías no tienen orden.

Problema típico: si hay miles de categorías, OHE puede explotar la dimensionalidad.

Label Encoding (LE): asigna números enteros a cada categoría. Útil sólo cuando existe un orden natural entre las categorías (ej. ["bajo","medio","alto"]).

Target Encoding (TE): sustituye cada categoría por una estadística (habitualmente la media) del target en esa categoría.

Ventaja: reduce dimensionalidad frente a OHE, conserva información útil.

Riesgo: data leakage si se calcula con el target de todo el dataset (hay que calcularlo solo en el conjunto de entrenamiento o aplicar smoothing / K-fold TE).

Transformar codigos a categóricas: cuando un identificador (p.e. postal code) no tiene significado numérico, convertirlo a category.

1.2 Cuándo usar qué

OHE → categorías < ~20 a 50 (dependiendo del dataset).

LE → categorías ordinales.

TE → muchas categorías + relación con el target + cuidadoso con leakage.

🟩 2. Reducción de cardinalidad de categorías (ej.: Postal Code)

Idea práctica: si un campo tiene demasiados valores (p.e. CP con 10k valores), reducir su cardinalidad antes de OHE:

Truncar el código (str[:5]) para agrupar por prefijo geográfico.

Mantener solo top-k categorías y agrupar el resto en "OTROS".

Agrupar según estadística (por ejemplo, bins por medianas).

Código ejemplo (truncado a 5 caracteres):

df["Postal_code_5_posiciones"] = df["Postal Code"].astype(str).str[:5]

🟩 3. Uso de OneHotEncoder de scikit-learn (ventajas vs pd.get_dummies)

OneHotEncoder permite manejo de categorías desconocidas y produce matrices (útil en pipelines).

Parámetros útiles:

handle_unknown="ignore" → evita error si aparece categoría nueva en test.

sparse_output=False → devuelve array denso (o sparse=True para ahorrar memoria).

Obtener nombres de columnas: ohe.get_feature_names_out().

Ejemplo:

from sklearn.preprocessing import OneHotEncoder

ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
encoded_postal_code = ohe.fit_transform(df[["Postal_code_5_posiciones"]])
encoded_df = pd.DataFrame(encoded_postal_code, columns=ohe.get_feature_names_out())
df = pd.concat([df, encoded_df], axis=1)


Notas prácticas:

sparse_output depende de la versión de scikit-learn; en versiones antiguas era sparse.

Para datasets grandes, mantener sparse (matriz dispersa) y usar algoritmos que acepten sparse matrices.

🟩 4. Target Encoding y relleno de nulos con la media por grupo

Técnica mostrada: calcular la media del target por grupo (p.e. por Postal Code) y:

usarla para rellenar NaN en Price, o

como feature adicional (TE).

Implementación segura: si se usa para modelado, calcular TE solo sobre el conjunto de entrenamiento y aplicar a validación/test. Alternativas robustas: K-fold target encoding, smoothing (mezcla con media global).

Ejemplo (relleno):

df["Postal_code_mean_price"] = df.groupby(["Postal Code"])["Price"].transform("mean")
df["Price"] = np.where(df["Price"].isna(), df["Postal_code_mean_price"], df["Price"])

🟩 5. Escalado y normalización — técnicas y cuándo aplicarlas

Se mostraron varias transformaciones del target (Price) que conviene conocer:

5.1 MinMaxScaler

Escala a [0,1]: X_scaled = (X - X.min())/(X.max()-X.min()).

Útil cuando se usan algoritmos basados en distancias (kNN, redes neuronales) y cuando queremos mantener la forma de la distribución.

Sensible a outliers (el mínimo y máximo los fijan el rango).

from sklearn.preprocessing import MinMaxScaler
min_max = MinMaxScaler()
df["Price_MinMax"] = min_max.fit_transform(df[["Price"]])

5.2 StandardScaler

Escala para tener media 0 y desviación estándar 1. Bueno para regresiones lineales, SVM, PCA.

from sklearn.preprocessing import StandardScaler
standard_scaler = StandardScaler()
df['Price_Standard_Scaled'] = standard_scaler.fit_transform(df[['Price']])

5.3 Transformaciones para normalizar (hacer más simétrica la distribución)

Log transform (np.log1p) — útil para variables sesgadas a la derecha y con ceros.
df["Price_log"] = np.log1p(df["Price"])

Root transforms (p.e. raíz cúbica) — menos agresivas que log.
df["Price_raiz_cubica"] = df["Price"] ** (1/3)

PowerTransformer (Yeo-Johnson o Box-Cox) — transforma para aproximar normalidad automáticamente.

from sklearn.preprocessing import PowerTransformer
power_transf = PowerTransformer()
df["Price_Power_trans"] = power_transf.fit_transform(df[["Price"]])


Consejo: visualizar (histograma, qq-plot) antes y después para comprobar que la transformación ayuda.

🟩 6. Visualización antes y después del escalado/transformación

Siempre comparar histogramas y boxplots:

df["Price"].hist(bins=100)
df["Price_log"].hist(bins=100)
df["Price_MinMax"].hist(bins=100)


Comprueba también estadísticas (.describe()) y outliers tras la transformación.

🟩 7. Buenas prácticas y riesgos vistos en el notebook

Data leakage con Target Encoding: si TE usa el target completo, introduces información del futuro. Solución: K-fold TE o cálculo solo en train.

Cardinalidad alta: OHE explota la dimensionalidad. Reducir cardinalidad (truncar, agrupar, top-k) o usar TE/embeddings.

Sparsidad en OHE: usar matrices sparse cuando haya muchas columnas resultantes.

Versiones de librerías: parámetros (ej. sparse_output) varían; verifica sklearn.__version__.

Escalado antes o después de OHE: escala sólo variables numéricas; OHE genera 0/1 que no necesariamente necesitan escalado.

Transformaciones reversibles: si transformas el target (p.e. log), recuerda revertir predicciones (np.expm1) antes de evaluar métricas en la escala original.

🟩 8. Fragmento de flujo práctico recomendado (resumen)

Explorar df.info(), isna().sum(), value_counts() para categóricas.

Relleno inicial de nulos simples (modo/mediana).

Reducir cardinalidad de categóricas altas (truncado o top-k).

OHE o TE según cardinalidad y riesgo de leakage.

Feature engineering (ej. Postal_code_mean_price) con cuidado de no filtrar información del test.

Escalado / transformaciones para numéricas según algoritmo.

Visualizar antes / después.

Guardar transformaciones (pipelines) para reproducibilidad.

🟩 9. Código compacto de ejemplo (integrado)
# 1. Crear prefijo postal de 5 posiciones
df["Postal_code_5_posiciones"] = df["Postal Code"].astype(str).str[:5]

# 2. Rellenar Price nulo con media por prefijo (si se hace para EDA)
df["Postal_code_mean_price"] = df.groupby("Postal_code_5_posiciones")["Price"].transform("mean")
df["Price"] = np.where(df["Price"].isna(), df["Postal_code_mean_price"], df["Price"])

# 3. OneHotEncoder (safe)
from sklearn.preprocessing import OneHotEncoder
ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
encoded_postal_code = ohe.fit_transform(df[["Postal_code_5_posiciones"]])
encoded_df = pd.DataFrame(encoded_postal_code, columns=ohe.get_feature_names_out())
df = pd.concat([df.reset_index(drop=True), encoded_df.reset_index(drop=True)], axis=1)

# 4. Escalados y transformaciones (ejemplos)
from sklearn.preprocessing import MinMaxScaler, StandardScaler, PowerTransformer
min_max = MinMaxScaler(); df["Price_MinMax"] = min_max.fit_transform(df[["Price"]])
standard_scaler = StandardScaler(); df["Price_Standard_Scaled"] = standard_scaler.fit_transform(df[["Price"]])
power_transf = PowerTransformer(); df["Price_Power_trans"] = power_transf.fit_transform(df[["Price"]])
df["Price_log"] = np.log1p(df["Price"])
df["Price_raiz_cubica"] = df["Price"] ** (1/3)