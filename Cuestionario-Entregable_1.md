1. **¿Qué columnas eliminaron inicialmente del dataset y por qué?**
* En este caso, observamos que la columna "asientos_traseros_plegables" tiene un porcentaje altísimo de nulos (70%), al igual que la "fecha_registro" que tiene un 50% de valores nulos. Vamos a eliminar ambas generando una nueva variable agrupe las variables con un porcentaje de nulos mayor al 50%. Además, la columna capacidad_deposito cuenta con 100% de valores nulos.

2. **Manejo de nulos, explicar qué se hizo con los nulos por cada columna**
* Empezando por el target, el precio tenía un porcentaje muy bajo de nulos, por lo que optamos por eliminarlos para limpiar la columna. Las siguiente variables tenían un porcnetaje importante de nulos (superior al 10%) y son variables categóricas, por lo que hemos sustituido los nulos imputando la moda en : tipo_coche, marca, bluetooth,alerta_lim_velocidad,aire_acondicionado y color. En el caso de la fecha_registro, que contaba con un 49% de nulos, la hemos elminado también.

3.**Análisis univariable, explicar alguna información interesante encontrada**
* Variables numércias: hemos detectado mediante .describe().T y el uso de histogramas que la columna "km" tiene un valor negativo, hemos filtrado y revisado, para posteriormente eliminarlo. En el caso de las columnas "precio" y "potencia" existem una serie de valores alejados de la media, pero no podemos tratarlos como outliers y eliminarlos, de momento. Hemos suavizado la tendencia del target con el uso del logaritmo en base 10.
* Variables categóricas: En el caso de la variable "tipo_gasolina", hemos detectado que tiene varios valores iguales escritos de forma diferente (Diesel y diesel), hemos unificado los conceptos. Hemos unificado también los conceptos "hybrid_petrol" y "electro" como "otros". Quedando así, solamente 3 valores.
4. **Análisis de correlación inicial, ¿Hay alguna variable correlacionada?**
*Existe una correlqación importante (cercana a 1) entre los valores de potenica y el precio, por lo que podemos deducir que a mayor potencia, mayor será el precio del vehículo.
4. Análisis de correlación inicial, ¿Hay alguna variable correlacionada?
Existe una correlqación importante (cercana a 1) entre los valores de potenica y el precio, por lo que podemos deducir que a mayor potencia, mayor será el precio del vehículo.

**5. Análisis variable vs target, ¿Hay algún insight interesante?**
En el caso de la relación entre las variables categóricas vs target los comportamientos son los siguiente:
Variables categóricas: 
- Tipo_gasolina: observamos que mientras que los coches con deposito diesel resultan los más económicos, la nueva categoría que hemos creado "other", la cual engloba tanto coche híbridos como eléctricos, resultan más caros que el resto de coches.
- Color: existe una distribución bastante equitativa entre los diferentes colores, aunque destacan los colores gris y azul como los que tienen unos precios más elevados de entre todos.
- Tipo_coche: aqui podemos observar que la opción más cara es la del modelo suv, seguido del convertible y el coupé. Los más económicos serían la van y el subcompact.
-Extras: en esta categoría englobamos los elementos añadibles al coche, como puede ser gps, buletooth o aire acondicionado. En estos caso, la tendencia suele ser que los coches son ligeramente más caros si tienen incorporado este tipo de extras, se percibe especialmente en el caso del limitador de velocidad y de la camara trasera.
- Modelo: en el caso del modelo, al tener tantos posible valores, hemos categorizado en las diferentes series de BMW(Serie 1: 118,120; Serie 3: 320, 330; etc...) de esta forma hemos podido visualizar claramente que la Serie 1 es la más económica, mientras que los modelos electricos y los de de la Serie 7 son los que tienen un precio más alto.
Variables numéricas:
- Km: mediante un scatterplot, podemos ver que los precios tienden a aumentar cuando el número de km que tiene el coche se acerca más a 0.
- Potencia: como comentamos en el punto de las correlaciones, cuando aymenta la potencia del coche,  tiende a aumentar también el precio.
6. **Transformación de categóricas a numéricas, ¿Qué variables van a transformar? ¿Que técnica se va usar?**
Vamos a transformar las variables tipo_gasolina y la nueva variable creada categoría, que engloba los diferrentes modelos dentro de cada una de ellas. Lo realizaremos mediante un OneHotEncoding.
7. **Escalar variables (usando minmaxscaler) y luego aplicar la correlación final de variables ¿Hay alguna variable finalmente correlacionada?**
Una vez realizado el MinMaxScaler, existe una correlación de 0.64 entre la potencia y el precio, un 0.39 entre el precio y la alerta del limitación de velocidad y una relación de -0.41 entre el número de km y el precio del coche.
8. **Subir un pantallazo con el nombre de TODAS las columnas que tiene el dataframe final final vfin y el tipo de dato que tiene, tip lo más sencillo es hacer un .info al dataframe y tomarle un pantallazo y subirlo, importante deben aparecer TODAS las columnas**

<img width="307" height="346" alt="image" src="https://github.com/user-attachments/assets/dc77cc60-394f-4d33-bd51-bc96753aedd7" />
