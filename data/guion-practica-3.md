Práctica 3: Predicción
Objetivos
El objetivo de esta práctica es trabajar con algoritmos de clasificación utilizando Python en el entorno Google Colab. Para ello, primero se practicará la predicción sobre el conjunto de datos Adult Census Income, utilizado en la práctica 2, para después trabajar en la predicción de un conjunto de datos de Accidentes de Tráfico, participando finalmente con los modelos generados en una competición de la plataforma Kaggle.
Parte I: Predicción sobre el conjunto de datos "Adult Census Income"
1. Importación de librerías
Comenzamos cargando las librerías que vamos a utilizar a lo largo de la práctica:
import pandas as pd
import seaborn as sns
import numpy as np

# Manejo de Tablas (DataFrames)
# Gráficos estadisticos avanzados
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import KFold
from sklearn.tree import DecisionTreeClassifier # Changed from RandomForestClassifier
from sklearn.ensemble import RandomForestClassifier # Import the RandomForestClassifier
from sklearn.metrics import accuracy_score

print("Librerías cargadas correctamente.")


2. Carga del dataset Adult
Se debe cargar el conjunto de datos de la misma forma que en la práctica 2:
# Cargar el conjunto de datos Adult y almacenarlo en un DataFrame,
# almacenando también los nombres de las variables

# URL del dataset Adult Census Income
url = '[https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data](https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data)'

# Nombres de las columnas, ya que el archivo raw no las tiene
headers = ['age', 'workclass', 'fnlwgt', 'education',
           'education-num', 'marital-status', 'occupation', 'relationship',
           'race', 'sex', 'capital-gain', 'capital-loss', 'hours-per-week',
           'native-country', 'income']

# Cargar el dataset
adult_df = pd.read_csv(url, names=headers)

# Mostrar las primeras 5 filas para verificar la carga
adult_df.head()


3. Preprocesamiento del conjunto de datos
Este conjunto de datos no tiene valores perdidos, pero aquí se debe incluir el preprocesamiento que se considere necesario. Al menos será necesario establecer la variable de clase u objetivo (income) y las características (el resto). Además, puesto que vamos a utilizar modelos que requieren variables numéricas, transformaremos estas variables.
# Separar características (X) y variable objetivo (y)
X = adult_df.drop('income', axis=1) # Todas las columnas excepto 'income'
y = adult_df['income']              # La columna 'income' es la variable objetivo

# Identificar columnas categóricas en X (ya separamos X e y anteriormente)
categorical_cols_X = X.select_dtypes(include='object').columns

# Aplicar One-Hot Encoding a las columnas categóricas de X
X_processed = pd.get_dummies(X, columns=categorical_cols_X, drop_first=True)

# Preprocesar la variable objetivo 'y'
# Eliminar espacios en blanco y convertir a 0 y 1
y_processed = y.str.strip().apply(lambda x: 1 if x == '>50K' else 0)

print("Forma de X_processed (Caracteristicas codificadas):", X_processed.shape)
print("Forma de y_processed (Variable Objetivo codificada):", y_processed.shape)

display(X_processed.head())
display(y_processed.head())


4. Particionamiento para validación cruzada
Puesto que después tendremos que comparar los resultados de distintos algoritmos, vamos a utilizar un esquema de particionamiento de validación cruzada con 5 particiones:
# Crear un esquema de validación cruzada con 5 particiones (folds)
kf = KFold(n_splits=5, shuffle=True, random_state=42)

print(f"Esquema de validación cruzada KFold creado con {kf.n_splits} particiones.")


En el código anterior, random_state=42 fija la semilla del generador de números aleatorios, asegurando que los datos se barajen de forma reproducible: cada vez que se ejecute el código con el mismo random_state, se obtendrán exactamente las mismas divisiones de datos. Esto es fundamental para poder comparar resultados de experimentos, ya que garantiza que las particiones de datos sean consistentes.
5. Entrenamiento y evaluación con distintos modelos de clasificación
A modo de ejemplo, aplicaremos al conjunto de datos dos clasificadores distintos, DecisionTreeClassifier y RandomForestClassifier para después poder comparar sus resultados.
Comenzamos aplicando DecisionTreeClassifier con KFold:
# Lista para almacenar las puntuaciones de precisión de cada fold
accuracy_scores_dt = []

# Inicializar el modelo de clasificación (usamos un DT como ejemplo)
model = DecisionTreeClassifier(random_state=42) # Changed to DecisionTreeClassifier

# Iterar sobre las particiones de KFold
for fold, (train_index, test_index) in enumerate(kf.split(X_processed, y_processed)): # Using X_processed and y_processed
    X_train, X_test = X_processed.iloc[train_index], X_processed.iloc[test_index]
    y_train, y_test = y_processed.iloc[train_index], y_processed.iloc[test_index]

    # Entrenar el modelo
    model.fit(X_train, y_train)

    # Realizar predicciones en el conjunto de prueba
    y_pred = model.predict(X_test)

    # Calcular la precisión y almacenarla
    accuracy = accuracy_score(y_test, y_pred)
    accuracy_scores_dt.append(accuracy)

    print(f"Fold {fold+1} Precisión: {accuracy:.4f}")

# Imprimir la precisión promedio de todos los folds
print(f"\nPrecisión promedio en validación cruzada: {np.mean(accuracy_scores_dt):.4f}")
print(f"Desviación estándar de la precisión: {np.std(accuracy_scores_dt):.4f}")


Ahora, haremos lo mismo aplicando RandomForestClassifier:
# Lista para almacenar las puntuaciones de precisión de cada fold para RandomForest
accuracy_scores_rf = []

# Inicializar el modelo RandomForestClassifier
model_rf = RandomForestClassifier(random_state=42) # Usamos random_state para reproducibilidad

# Iterar sobre las particiones de KFold
print("Evaluando RandomForestClassifier con KFold (5 particiones): ")
for fold, (train_index, test_index) in enumerate(kf.split(X_processed, y_processed)): # Usando los datos preprocesados
    X_train, X_test = X_processed.iloc[train_index], X_processed.iloc[test_index]
    y_train, y_test = y_processed.iloc[train_index], y_processed.iloc[test_index]

    # Entrenar el modelo
    model_rf.fit(X_train, y_train)

    # Realizar predicciones en el conjunto de prueba
    y_pred_rf = model_rf.predict(X_test)

    # Calcular la precisión y almacenarla
    accuracy_rf = accuracy_score(y_test, y_pred_rf)
    accuracy_scores_rf.append(accuracy_rf)

    print(f"Fold {fold+1} Precisión RandomForest: {accuracy_rf:.4f}")

# Imprimir la precisión promedio de todos los folds para RandomForest
print(f"\nPrecisión promedio en validación cruzada (RandomForest): {np.mean(accuracy_scores_rf):.4f}")
print(f"Desviación estándar de la precisión (RandomForest): {np.std(accuracy_scores_rf):.4f}")


6. Comparación de resultados
Ahora, comparamos los resultados de ambos modelos:
# Comparar los resultados de ambos modelos
print("\n--- Comparación de Modelos ---")

print(f"Decision Tree Classifier Precisión promedio: {np.mean(accuracy_scores_dt):.4f} (Desv. estándar: {np.std(accuracy_scores_dt):.4f})")
print(f"Random Forest Classifier Precisión promedio: {np.mean(accuracy_scores_rf):.4f} (Desv. estándar: {np.std(accuracy_scores_rf):.4f})")

if np.mean(accuracy_scores_rf) > np.mean(accuracy_scores_dt):
    print("\nEl modelo RandomForestClassifier tuvo un mejor rendimiento promedio.")
elif np.mean(accuracy_scores_rf) < np.mean(accuracy_scores_dt):
    print("\nEl modelo DecisionTreeClassifier tuvo un mejor rendimiento promedio.")
else:
    print("\nAmbos modelos tuvieron un rendimiento promedio similar.")


7. Ajuste de parámetros para mejorar los resultados
Los algoritmos de clasificación tienen distintos parámetros que se pueden modificar, para ajustarse a los datos o al problema a resolver. Esto nos permite repetir los entrenamientos con distintos parámetros para obtener mejores resultados. Cada algoritmo tiene sus parámetros, así como valores por defecto para los mismos que se usan en caso de no ser modificados. Esta información se puede obtener en la documentación de cada modelo, o en la información de la implementación que se esté manejando.
Por ejemplo, en el caso del DecisionTreeClassifier en scikit-learn tiene varios parámetros a ajustar para controlar cómo se construye el árbol de decisión. Algunos de los más importantes son los siguientes:
criterion: Define la función para medir la calidad de una división. Puede ser 'gini' (para la impureza de Gini) o 'entropy' (para la ganancia de información).
splitter: Estrategia utilizada para elegir la división en cada nodo. Puede ser 'best' (la mejor división) o 'random' (la mejor división aleatoria).
max_depth: La profundidad máxima del árbol. Si es None, los nodos se expanden hasta que todas las hojas son puras o hasta que todas las hojas contienen menos de min_samples_split muestras. Limitar la profundidad puede ayudar a prevenir el sobreajuste.
min_samples_split: El número mínimo de muestras que se requieren para dividir un nodo interno. Si un nodo tiene menos muestras que este valor, no se dividirá.
min_samples_leaf: El número mínimo de muestras que debe tener una hoja. Una división sólo se considerará si, después de la división, cada una de las ramas deja al menos este número de muestras en cada nodo hoja.
max_features: El número de características a considerar al buscar la mejor división. Puede ser un int, float, 'auto', 'sqrt', 'log2', o None.
random_state: Controla la aleatoriedad del estimador. Es útil para la reproducibilidad, especialmente cuando splitter se establece en 'random' o max_features es menor que el número total de características.
max_leaf_nodes: Crece el árbol con max_leaf_nodes de la mejor manera primero. Si es None, el número ilimitado de nodos hoja.
Estos parámetros te permiten ajustar el equilibrio entre el sesgo (bias) y la varianza (variance) del modelo, ayudando a controlar el sobreajuste y el subajuste. Experimentar con ellos es clave para encontrar el mejor rendimiento para un conjunto de datos.
Parte II: Trabajo a Realizar sobre el conjunto de datos de "Accidentes de tráfico"
Tomando como base lo realizado hasta ahora, se debe realizar un análisis comparativo de al menos tres técnicas distintas de clasificación sobre el conjunto de datos de "Accidentes de tráfico".
Hay que crear un nuevo Cuaderno (.ipynb) y completar los siguientes puntos. Documenta cada paso con celdas de Texto explicativas.
1. Carga del Dataset
Descarga el dataset "Accidentes22_trn.csv" desde Platea, y súbelo al entorno Colab arrastrándolo a la barra lateral de archivos (icono de carpeta a la izquierda). Una vez hecho esto, puedes cargarlo con:
# Cargar el dataset 'Accidentes22_trn.csv'
df_accidentes = pd.read_csv('Accidentes22_trn.csv')

# Mostrar las primeras 5 filas para verificar la carga
display(df_accidentes.head())


2. Preprocesamiento
El preprocesamiento a realizar dependerá de la técnica a utilizar, y se puede ir modificando para intentar obtener mejores resultados. En particular, debes atender a aspectos como:
Comprobar si hay valores perdidos, y si es necesario gestionarlos (eliminando las filas o imputando los valores).
Normalización: aplicar normalización si se considera necesario en función de las técnicas de clasificación que se utilicen.
Discretización o conversión a numérica: de la misma forma, aplicar discretización o convertir variables a numéricas si se considera necesario.
3. Análisis exploratorio de datos (EDA)
Utiliza los gráficos que consideres adecuados para comprender los valores y distribuciones de las distintas variables.
4. Particionado
Utiliza un esquema de validación cruzada con 5 particiones, tal como se hace en el ejemplo del conjunto de datos Adult Census Income para permitir la comparación de los resultados de las distintas técnicas.
5. Entrenamiento y evaluación con distintos modelos de clasificación
Aplicar distintos clasificadores, al menos de 3 tipos distintos, para obtener modelos de clasificación, guardando sus resultados para la posterior comparación.
6. Comparación de resultados
Comparar los resultados obtenidos por los distintos modelos.
7. Repetir los experimentos, intentando mejorar los resultados
Repetir el proceso con los distintos modelos, cambiando preprocesamiento o modificando parámetros de los modelos, para intentar mejorar los resultados. Comparar los resultados y documentar el proceso para seleccionar las mejores combinaciones de preprocesamientos, técnicas y parámetros.
8. Entrega
Incorporar todas las explicaciones necesarias en celdas de texto, así como el código generado en el fichero .ipynb y subirlo a la plataforma.
Parte III: Competición Kaggle de "Accidentes de tráfico"
Una vez practicada la clasificación sobre el conjunto de datos de Accidentes de Tráfico, el objetivo es afinar más las distintas técnicas de clasificación practicadas para participar en una competición kaggle con el resto de alumnos del máster, intentando obtener los mejores resultados.
La plataforma Kaggle está disponible en: https://www.kaggle.com/. Es necesario disponer de una cuenta en Kaggle, o crearla, para poder acceder a la competición desde: https://www.kaggle.com/t/ee75f02d96664d82bfd66ace860489c6.
1. Descripción del problema
El conjunto de datos consiste en información sobre accidentes de tráfico. El objetivo es predecir si un accidente provocará fallecidos, heridos o daños materiales. De esta forma, la variable a predecir se refiere a las consecuencias del accidente:
FAT (Fatalities): el accidente provocó fallecidos.
INJ (Injuries): el accidente provocó heridos (pero no fallecidos).
PRO (Property damages): el accidente sólo provocó daños materiales.
2. Instrucciones
Se deben seguir las siguientes instrucciones, utilizando como punto de partida los resultados del apartado anterior de esta práctica, ajustándolos para mejorar los porcentajes de clasificación en la clasificación pública:
Recordad que la práctica es individual.
Utilizad el fichero "Accidentes22_trn.csv", ya utilizado en el apartado anterior.
Aplicad el esquema de particiones entrenamiento/prueba que se considere adecuado, justificándose en el texto.
Utilizad el fichero "Accidentes22_tst.csv", con datos que no disponen del valor de la variable objetivo, para realizar la predicción de estos valores.
Guardad las predicciones obtenidas en un fichero de resultados, que debe tener el formato del fichero "Ejemplo Entrega.csv" y tantas filas como datos hay en el fichero "Accidentes22_tst.csv".
Subir el resultado de la predicción a la competición Kaggle habilitada.
Repetir el proceso con distintos modelos y ajustando sus parámetros para mejorar los resultados.
Se podrán subir un máximo de 20 predicciones por día.
En la evaluación de esta parte de la práctica se tendrá en cuenta:
La descripción del proceso seguido hasta obtener el modelo con el que hayáis obtenido el mejor resultado y las conclusiones, que deberá reflejarse en un nuevo cuaderno de Google Colab (50%).
El porcentaje de acierto obtenido en la clasificación pública (25%).
El porcentaje de acierto en la clasificación privada (25%).
