# Pipeline de churn — Competencia 2

Pipeline productivo que procesa, mes a mes, el archivo de clientes de un banco y genera:

1. **La lista para marketing**: `output/churn_<yyyymm>.csv`, con `numero_de_cliente`, `probabilidad` y `enviar`
   (1 = se contacta al cliente con la campaña de retención, 0 = no), más `posicion` (orden por score) y `estrategia`.
2. **El reporte de seguimiento** (dashboard): acumulativo, muestra todos los meses procesados y se actualiza solo
   mientras corre cada mes.

Cada mes la lista tiene que estar lista en **15 minutos como máximo**, desde que se copia el archivo en `input/`.
Corren **tres estrategias** (S1, S2 y S3). **La elegida** (S1 o S3, la que gane el test de 201910) es la única que corre
contra el reloj y escribe la lista; las otras corren después, solo para compararlas en el reporte. S2 es el respaldo:
si la elegida falla, la lista la escribe S2.

---

## Índice

1. [Instalación](#instalación)
2. [Uso](#uso)
3. [Estructura](#estructura)
4. [Qué mes se usa para qué](#qué-mes-se-usa-para-qué)
5. [Por qué una ventana de 10 meses y por qué S2](#por-qué-una-ventana-de-10-meses-y-por-qué-s2)
6. [Flujos (DAG) y qué decide cada chequeo](#flujos-dag-y-qué-decide-cada-chequeo)
7. [Estrategia S1, paso a paso](#estrategia-s1-paso-a-paso)
8. [Estrategia S2, paso a paso](#estrategia-s2-paso-a-paso)
9. [Estrategia S3, paso a paso](#estrategia-s3-paso-a-paso)
10. [Almacenamiento](#almacenamiento)
11. [Dashboard](#dashboard)
12. [Tiempos y memoria](#tiempos-y-memoria)
13. [Cómo agregar una estrategia](#cómo-agregar-una-estrategia)

---

## Instalación

Hace falta Python ≥ 3.10. Funciona en Linux y macOS.

```bash
bash tools/setup.sh
```

Crea un entorno `.venv/` dentro de la carpeta. Si la máquina no deja crear entornos, instala con `pip install --user`
(y entonces los comandos se corren con `python3` en vez de `.venv/bin/python`). En macOS además resuelve la librería
OpenMP que necesita LightGBM, sin instalar nada en el sistema.

Probado en Ubuntu 24.04 con el Python del sistema (3.12), sin `python3-venv`, 8 núcleos y 16 GB: ahí no se puede crear
el entorno y Ubuntu bloquea `pip` fuera de un entorno (PEP 668), así que `setup.sh` instala con `--user` en `~/.local`
sin tocar los paquetes del sistema. Si la máquina no tiene internet, bajar los paquetes en otra y pasarlos en una carpeta:

```bash
# en una máquina con internet (mismo tipo de procesador y Python 3.12):
pip download -r requirements.txt -d wheels/
# en la máquina sin internet:
PIP_NO_INDEX=1 PIP_FIND_LINKS=wheels/ bash tools/setup.sh
```

La máquina más chica prevista: **16 GB de RAM y 8 núcleos**. Hilos y memoria se ajustan en `config/settings.py`,
con un JSON (`--config archivo.json`) o con variables de entorno: `PIPELINE_THREADS=4`, `PIPELINE_DUCKDB_MEMORY_LIMIT=4GB`.

## Uso

```bash
# 0. El archivo crudo de la competencia va en data/ (no está en git: 711 MB, más que el límite de GitHub)
cp <donde esté>/competencia_02_crudo.csv.gz data/

# 1. Una sola vez: cargar la historia 201901–201912 (≈ 30 s; lee data/competencia_02_crudo.csv.gz)
.venv/bin/python main.py setup

# 2. Una sola vez: definir las estrategias con datos 2019 (horas; si se corta, relanzarlo sigue donde quedó)
.venv/bin/python main.py train

# 3. Cada mes: copiar el archivo a input/ y procesarlo (abre el dashboard en el navegador)
cp tools/entradas_simuladas/202001.csv input/
.venv/bin/python main.py run

# Abrir el dashboard sin procesar nada / ver los pasos de cada flujo
.venv/bin/python main.py dashboard
.venv/bin/python main.py dag
```

- `run` sin argumentos procesa, en orden de mes, todos los archivos de `input/` que todavía no se procesaron.
  `run input/202003.csv` procesa uno solo. `--force` reprocesa un archivo ya procesado. `--sin-dashboard` no abre el
  navegador.
- En una VM sin pantalla, el dashboard no se abre solo: el comando muestra la dirección (`http://localhost:8501`), que
  se abre desde otra computadora con un túnel: `ssh -L 8501:localhost:8501 usuario@vm`.

**Archivos de prueba** (202001–202006) y **simulacros de fallas**:

```bash
.venv/bin/python tools/make_inputs.py                                           # lee data/competencia_02_crudo.csv.gz
.venv/bin/python tools/make_inputs.py --romper mcomisiones --mes 202004        # variable rota
.venv/bin/python tools/make_inputs.py --agregar-mes 202004 --mes 202005       # dos meses en un archivo
```

Quedan en `tools/entradas_simuladas/` (no en `input/`: copiarlos es lo que dispara el proceso). Los meses 202007 en
adelante no se generan: son los que se procesan en la clase.

**Prueba rápida del circuito completo** (≈ 2 min de `train` y 1 min por mes; los resultados no sirven para decidir):

```bash
export PIPELINE_QUICK_TEST=1 PIPELINE_STORE_DIR=store_prueba PIPELINE_INPUT_DIR=input_prueba PIPELINE_OUTPUT_DIR=output_prueba
.venv/bin/python main.py setup && .venv/bin/python main.py train && .venv/bin/python main.py run
```

---

## Estructura

En la raíz hay solo dos archivos de código: `main.py` (el comando) y `orchestrator.py` (el orden de los pasos).
Cada componente vive en su carpeta, y cada paso del orquestador dice en qué carpeta está su código
(`main.py dag` lo muestra).

```
pipeline_c2/
├── main.py           el único comando: setup | train | run | dashboard | dag
│                     (lee input/, llama al orquestador, abre el dashboard)
├── orchestrator.py   el DAG: orden de los pasos, qué hacer si falla un chequeo, seguir después de un corte
├── README.md
├── requirements.txt
│
├── data/             el archivo crudo de la competencia (competencia_02_crudo.csv.gz; no va a git)
├── config/           rutas, hilos, memoria, semillas, estrategias activas, elegida, aritmética de meses
├── ingestion/        paso 1: leer input/<yyyymm>.csv, chequear el archivo, agregarlo a la historia, clases
├── quality/          paso 2: columnas, faltantes, variables rotas, PSI → alertas
├── features/         paso 3: arreglo de variables rotas, ranking de pesos, lags y deltas
├── modeling/         LightGBM (undersampling, semillas, dataset armado mes a mes) + Optuna (solo offline)
├── strategies/
│   ├── base.py       lo que toda estrategia tiene que definir (y la maquinaria común: semillas, caché de modelos)
│   ├── runner.py     correr una estrategia sobre un mes, escribir la salida, backtest
│   ├── s1_us10/      recipe.py + params.json (escrito por la búsqueda offline)
│   └── s2_estatica/  recipe.py + params.json (copia la receta de S1)
├── evaluation/       curva de ganancia, AUC, métricas reales del mes M−2, cierre del mes
├── storage/          dónde vive todo lo calculado (parquet por mes + SQLite)
├── dashboard/        app de Streamlit (solo lee storage) + launcher que lo abre
├── tools/            make_inputs.py (202001–202006 desde el crudo), simulacros, setup.sh
└── input/  output/  store/       (datos de ejecución, no van al repositorio)
```

---

## Qué mes se usa para qué

### La regla de las clases: siempre dos meses de atraso

La clase de un cliente en el mes m depende de si aparece en m+1 y en m+2:

| Aparece en m+1 | Aparece en m+2 | Clase |
|---|---|---|
| sí o no | sí | CONTINUA |
| no | no (o m+2 todavía no llegó) | BAJA+1 |
| sí | no | BAJA+2 |

Por eso, **cuando llega el mes M, recién ahí el mes M−2 tiene su clase completa**; del mes M−1 solo se sabe quién
es BAJA+1. Con la historia 2019 sola: 201901–201910 tienen clase completa, 201911 solo BAJA+1, 201912 nada.

### Antes de la clase: definir las estrategias (offline, solo datos 2019)

El esquema de la clase (búsqueda, validación, test y reentreno final, siempre empezando en 201901), corrido dos meses
hacia atrás, a los últimos meses que sí tienen clase (**opción A**):

| Para qué | Meses |
|---|---|
| Búsqueda de hiperparámetros (Optuna): entrena | 201901 – 201908 |
| Búsqueda: valida (AUC, número de árboles) | 201909 |
| Modelo de S1: el intento más rápido a menos de 0,003 de AUC del mejor | 201909 |
| Porcentaje de clientes a contactar de S1 (20 semillas) | 201909 |
| Modelo y porcentaje de S3 (rolling, 20 semillas por candidato) | 201906 – 201909 |
| Test de S1 y de S3: un mes que nadie usó para decidir (20 semillas, entrenadas con 201901–201908) | 201910 |
| Reentreno final = modelo de S2 (20 semillas) | 201901 – 201910 |
| Backtest (ver abajo) | 201911, 201912 |

### En producción: cada mes M (la lista en ≤ 15 minutos)

| Mes | Uso |
|---|---|
| M | se predice (solo datos crudos, sin clase) |
| M−1, M−2 | historia para calcular lags y deltas de M |
| M−2 | ya tiene clase completa: (a) ganancia y AUC reales de lo que se predijo para él, (b) último mes del entrenamiento de S1 y S3 |
| M−11 … M−2 | los 10 meses con los que S1 y S3 se reentrenan |

Mes por mes:

| Llega | S1 y S3 entrenan con (10 meses) | Predice | Se mide la ganancia real de |
|---|---|---|---|
| 202001 | 201902 – 201911 | 202001 | 201911 (backtest) |
| 202002 | 201903 – 201912 | 202002 | 201912 (backtest) |
| 202003 | 201904 – 202001 | 202003 | 202001 |
| 202004 | 201905 – 202002 | 202004 | 202002 |
| 202005 | 201906 – 202003 | 202005 | 202003 |
| 202006 | 201907 – 202004 | 202006 | 202004 |
| **202007** (clase) | 201908 – 202005 | 202007 | 202005 |
| **202008** (clase) | 201909 – 202006 | 202008 | 202006 |
| **202009** (clase) | 201910 – 202007 | 202009 | 202007 |

S2 entrena siempre con 201901–201910 (no reentrena).

**Los meses 202001–202006 se procesan antes de la clase**, de a uno, como si fueran los meses reales: son el ensayo
del pipeline. Cada uno queda en la historia y sirve para los lags de los meses siguientes, para medir la ganancia
real dos meses después y para el reentreno mensual de S1 y S3. **Nunca se usan para elegir hiperparámetros, el porcentaje a
contactar ni la receta**: eso se fija con 2019.

### Backtest: ganancia real desde el primer mes

El reporte muestra la ganancia real de un mes dos meses después de predecirlo. La primera predicción del pipeline es
202001, así que sin ayuda la primera ganancia real aparecería recién con 202003. Para no tener esa parte vacía, en
`train` se predicen 201911 y 201912 **como si el pipeline ya hubiera estado funcionando**: con modelos entrenados solo
con meses anteriores (201911 con 201901–201909; 201912 con 201901–201910). Cuando llega 202001, 201911 tiene clase y
el reporte muestra cuánto habría ganado esa lista; con 202002, lo mismo para 201912. Usa solo datos 2019 y en el
reporte figuran como "backtest". S2 no predice 201911: su modelo usa 201910, cuya clase recién se conoce en 201912.

---

## Por qué una ventana de 10 meses y por qué S2

**La preocupación.** Los hiperparámetros solo pueden elegirse con 2019. Si S1 se reentrena con los últimos 10 meses,
en 202009 aprende casi solo de 2020, con hiperparámetros elegidos en otro año.

**Qué deciden los hiperparámetros y qué no.** No guardan lo que el modelo aprendió: son la forma de aprender
(tamaño de los árboles, mínimo de clientes por hoja, velocidad de aprendizaje, cuánta muestra ve cada árbol). Los
patrones ("los clientes cuyo saldo cae y dejan de usar la tarjeta se van") salen de los datos de cada reentreno, así
que con la ventana de 10 meses se aprenden de datos recientes. Lo que sí depende de los hiperparámetros es sobre todo
**el tamaño de los datos**: por ejemplo, `min_data_in_leaf` o un número fijo de árboles significan otra cosa con 1,3
millones de filas que con 2,6 millones.

**Por qué 10 meses y no "desde 201901".**

| | Creciente (201901 … M−2) | Últimos 10 meses (M−11 … M−2) |
|---|---|---|
| Tamaño en 202009 | 19 meses, ≈ 2,6 M filas | 10 meses, ≈ 1,4 M filas, siempre igual |
| Tiempo y memoria | crecen cada mes | constantes |
| Peso de 2020 | diluido por 2019 | en 202009 la ventana es 201910–202007: casi todo 2020 |
| Relación con lo offline | el tamaño se aleja del que se probó | el mismo tamaño del reentreno final (201901–201910) |

**Cómo se controla que no salga mal: S2.** S2 es el modelo de 2019 sin reentrenar nunca: conserva los hiperparámetros
*y* los patrones de 2019. S1 conserva los hiperparámetros pero aprende los patrones de nuevo cada mes. El dashboard
muestra la ganancia real de las dos, mes a mes: si reentrenar con hiperparámetros de 2019 sobre datos de 2020 empeora
las cosas, S1 queda por debajo de S2 y es la señal para revisar la elegida. Además, después de la búsqueda se
revisa que los mejores intentos de Optuna estén cerca entre sí (si lo bueno aparece en una zona amplia de
hiperparámetros, y no en un único punto, es más probable que sirva en otro año). S2 es también el respaldo: si la
elegida falla, o no le alcanza el tiempo para ninguna semilla, la lista sale del modelo de S2.

La consigna lo permite así: "se puede reentrenar dentro del pipeline mes a mes, siempre que se respete el límite de
tiempo", con las estrategias definidas con 201901–201912.

---

## Flujos (DAG) y qué decide cada chequeo

```bash
.venv/bin/python main.py dag      # lista los pasos de cada flujo y la carpeta de cada uno
```

**setup** (una vez): `cargar_historia` → `calcular_clases` → `perfilar_historia`.

**train** (una vez, offline): `variables_historia` → `s1_buscar_hiperparametros` → `s1_elegir_corte_y_testear` →
`s2_entrenar_modelo_estatico` → `s3_elegir_candidatos` → `s3_rolling_2019` → `s3_elegir_modelo_y_corte` →
`s3_test_201910` → `backtest_2019`.

**run** (cada mes):

```mermaid
flowchart TB
    subgraph A["A. Validación, historia y medición (dentro del límite de 15 min)"]
        direction LR
        F[input/yyyymm.csv] --> S1[1. leer_archivo] --> S2[2. chequear_columnas] --> S3[3. chequear_contenido]
        S3 --> S4[4. agregar_a_historia] --> S5[5. calcular_clases] --> S6[6. medir M−2]
    end
    subgraph B["B. Predicción (dentro del límite de 15 min)"]
        direction LR
        S7[7. variables_del_mes] --> S8[8. estrategia elegida S1 o S3] --> S9[9. escribir_salida: fin del tiempo límite]
    end
    subgraph C["C. Comparación y cierre (fuera del límite)"]
        direction LR
        S10[10–11. las otras estrategias] --> S12[12. cerrar_mes]
    end
    S5 --> S7
    S9 --> S10
```

Qué hace cada paso:

1. **leer_archivo** (`ingestion/`). Mira el archivo antes de tocar nada: que se llame `<yyyymm>.csv`, que no se haya
   procesado ya, que estén en la historia los dos meses anteriores (sin ellos no hay lags ni clases) y que no haya
   meses posteriores (no se reescribe el pasado). Lo lee, se queda solo con las filas del mes del nombre y con una fila
   por cliente.
2. **chequear_columnas** (`quality/`). Compara las columnas con las de 2019: las que faltan se crean vacías, las que
   sobran se ignoran, y los valores que no son números quedan vacíos.
3. **chequear_contenido** (`quality/`). Busca variables rotas (un solo valor para todos los clientes), variables con
   muchos más vacíos que en 2019 y variables cuya distribución cambió fuerte contra 2019 (PSI). Solo avisa: los
   arreglos los hace el paso 7.
4. **agregar_a_historia** (`ingestion/`). Guarda el mes en `store/historia/crudo/<yyyymm>.parquet`. Desde acá el mes
   forma parte de la historia.
5. **calcular_clases** (`ingestion/`). Con el mes nuevo, el mes M−2 ya tiene su clase completa (se sabe si cada
   cliente se fue o siguió). Recalcula `clase_ternaria`.
6. **medir_meses_con_clase** (`evaluation/`). Para cada predicción guardada de M−2: ganancia y AUC reales de cada
   estrategia. Es lo que el reporte muestra "dos meses después".
7. **variables_del_mes** (`features/`). Prepara las variables del mes nuevo con la receta: arregla las rotas (valor
   del mes anterior), pasa los pesos a ranking del mes y calcula lags y deltas leyendo M−1 y M−2 ya guardados (≈ 30 s).
8. **estrategia elegida** (`strategies/` + `modeling/`). La elegida (S1 o S3) reentrena con los últimos 10 meses con
   clase todas las semillas que entren en el tiempo, predice el mes y marca `enviar = 1` para su porcentaje de
   clientes.
9. **escribir_salida**. Escribe `output/churn_<yyyymm>.csv` con la lista de la elegida (o de S2, si la elegida falló).
   **Acá para el reloj de 15 minutos.**
10. y 11. **las otras estrategias**. Ya fuera del reloj, S2 predice con su modelo de 2019 y la otra que reentrena
   (S3 o S1) entrena 3 semillas y predice. Solo sirven para compararlas en el reporte.
12. **cerrar_mes** (`evaluation/`). Registra el archivo como procesado y controla que la salida se haya entregado en
   15 minutos.

Los pasos 6 y 7 no dependen entre sí: los dos necesitan solo el paso 5. El paso 6 tarda menos de un segundo. Cada
paso escribe su estado en la base y el dashboard lo muestra en vivo (el mismo diagrama está en la pestaña
Metodología).

| Chequeo | Decisión |
|---|---|
| El nombre no es `<yyyymm>.csv` | se detiene |
| El archivo ya se procesó | se detiene (salvo `--force`) |
| Ya hay meses posteriores en la historia | se detiene (no se reescribe el pasado) |
| Faltan M−1 o M−2 en la historia | se detiene: sin ellos no hay lags ni clases |
| `foto_mes` trae otros meses además de M | se quedan las filas de M, aviso |
| `foto_mes` no trae M | se detiene |
| Clientes repetidos o sin número | se queda la primera fila de cada cliente, aviso |
| Falta una columna original | se crea vacía, aviso (grave si es de las 20 más importantes del modelo) |
| Sobra una columna | se ignora, aviso |
| Valores no numéricos en una columna numérica | quedan vacíos, aviso |
| Variable rota (un solo valor en el mes) | aviso (grave si es de las 20 más importantes); S1 y S2 la arreglan (paso 1) |
| Faltantes inesperados (10 puntos más que el máximo de 2019) | aviso; LightGBM maneja los vacíos |
| PSI > 0,25 contra 201901–201910 | aviso; las variables en pesos se convierten en ranking (paso 2) |
| A la elegida no le alcanza el tiempo para 3 semillas | sigue con las que entrenó, aviso; si no entrenó ninguna, usa el modelo de S2 (grave) |
| Falla la elegida | la salida la escribe S2 (respaldo), grave |
| Falla otra estrategia | aviso; la salida ya estaba escrita |
| La salida se entrega después de los 15 minutos | grave |

Cada paso es reutilizable: si lo que produce ya está guardado, no se recalcula. Si una corrida se corta a la mitad,
volver a lanzarla sigue desde donde quedó (por ejemplo, las semillas ya entrenadas se leen de disco).

---

## Estrategia S1, paso a paso

**"Undersampling del 10 % por árbol, con ranking de las variables en pesos, con un modelo rápido, reentrenada cada
mes."**
Código: `strategies/s1_us10/recipe.py`. Resultado de la definición offline: `strategies/s1_us10/params.json`.

Una estrategia es la receta completa, no solo el modelo: qué meses usa, cómo arregla los datos, qué variables
construye, cómo entrena, cuántas semillas promedia y a cuántos clientes contacta. Los pasos 1 a 5 se aplican igual
en el entrenamiento offline y en producción: es el mismo código (`features/build.py`, `modeling/`).

**Paso 1. Arreglar las variables rotas.**
Una variable está *rota* en un mes si tiene un solo valor para todos los clientes (todo cero, todo igual o todo
vacío), cuando en la historia 2019 tiene más de uno en al menos la mitad de los meses.
Arreglo: se reemplaza por el valor (ya arreglado) que tenía cada cliente el mes anterior. Si el cliente no estaba el
mes anterior, queda vacía. Siempre genera una alerta.
*Ejemplo:* `mcomisiones` vale 0 para todos en 202008 → cada cliente recibe su valor de 202007.
Pasa en los datos reales: en 2019 hay 2 variables rotas en 201904, 7 en 201905 y 14 en 201910; en 2020 hay 6 en
202002 y 47 en 202006 (rentabilidad, comisiones, cajas, cajeros, app…). Los meses de entrenamiento se arreglan con
la misma regla. `tmobile_app` y `cmobile_app_trx` están vacías hasta 201906 porque la app todavía no existía: la
regla las marca, pero el arreglo no las cambia (el mes anterior también está vacío).

**Paso 2. Sacar la inflación de las variables en pesos.**
Cada variable en pesos (empieza con `m`, `Master_m` o `Visa_m`, como `mcuentas_saldo`) se reemplaza por su posición
(percentil) entre los clientes de ese mes: los positivos van de 0 a 1 según su lugar entre los positivos, los negativos
de 0 a −1 según su tamaño entre los negativos, el cero queda en cero y el vacío queda vacío.
*Ejemplo:* un saldo de $100.000 en 2019 y uno de $150.000 en 2020 pueden ocupar el mismo percentil, porque los saldos
de todos subieron con la inflación. El modelo ve "este cliente está entre el 10 % con más saldo", que no depende de
la inflación.

**Paso 3. Lags y deltas de 1 y 2 meses.**
Para cada variable (ya arreglada y rankeada): su valor del mes anterior (lag1), el de hace dos meses (lag2) y cuánto
cambió (delta1 = hoy − lag1, delta2 = hoy − lag2). Son 152 variables × 5 = 760. Como se calculan sobre el ranking, un
delta dice "cuánto se movió el cliente en el ranking", no "cuántos pesos agregó la inflación". Un cliente que no estaba
ese mes queda vacío.

**Paso 4. Clase a predecir.**
Positivo = BAJA+1 o BAJA+2. La ganancia cuenta solo los BAJA+2: +1.072.500 por cada BAJA+2 contactado, −27.500 por
cualquier otro contacto.

**Paso 5. LightGBM con undersampling del 10 % por árbol.**
Cada árbol usa una parte de los positivos (`bagging_fraction`) y solo el 10 % de esa parte de los CONTINUA
(`bagging_fraction × 0,1`), sorteados de nuevo en cada árbol. Entre todos los árboles, el modelo ve casi todos los
CONTINUA, pero cada árbol tarda mucho menos. Ese ahorro de tiempo es lo que permite reentrenar todos los meses dentro
de los 15 minutos.

**Paso 6. Hiperparámetros, porcentaje a contactar y test (offline, una sola vez, solo datos 2019).**
1. Búsqueda con Optuna, desde cero, con el undersampling fijo en 10 %: 100 intentos, entrenando con 201901–201908 y
   validando en 201909. Puntaje = AUC en 201909; el mismo mes corta el entrenamiento cuando el AUC deja de mejorar
   (early stopping), y eso fija el número de árboles. Se buscan: `num_leaves` (8–256), `learning_rate` (0,01–0,3),
   `min_data_in_leaf` (20–5000), `feature_fraction` (0,1–1) y `bagging_fraction` (0,2–1).
2. Elegir el modelo: no el mejor intento, sino **el más rápido entre los que quedan a menos de 0,003 de AUC del
   mejor**. Una semilla mueve el AUC ≈ 0,001, así que esas diferencias son chicas, y un modelo más rápido deja entrar
   más semillas en los 15 minutos. Con los 100 intentos reales: el mejor es el 54 (AUC 0,94453, 252 hojas, 1.054
   árboles, 237 s por semilla en la búsqueda); el elegido es el **99** (AUC 0,94191, 219 hojas, 482 árboles, 105 s).
3. Porcentaje a contactar: con el modelo elegido se entrenan **20 semillas** con 201901–201908. Se promedian sus
   curvas de ganancia en 201909 (ganancia si se contacta al 0,1 %, 0,2 %, …, 20 % de clientes con más score) y el
   porcentaje donde el promedio es máximo es **el porcentaje a contactar**.
4. Test: las mismas 20 semillas se aplican a 201910, un mes que la búsqueda nunca vio; se informa la ganancia (al
   porcentaje fijado) y el AUC de cada semilla y su promedio.
5. Estabilidad: se guardan los 10 mejores intentos, para ver si los hiperparámetros buenos forman una zona o un punto.

**Paso 7. Producción, cada mes M.**
Se reentrenan semillas con los mismos hiperparámetros y número de árboles sobre los últimos 10 meses con clase
completa (M−11 a M−2), se promedian sus scores y se marca `enviar = 1` para el porcentaje de clientes con score más
alto fijado en el paso 6. Cuántas semillas: si S1 es la elegida, todas las que entren en el tiempo (hasta 20); si no,
3, después de escribir la salida (ver [semillas y tiempo](#semillas-y-tiempo)). `probabilidad` es ese score promedio: por el undersampling está inflado (no es una
probabilidad calibrada), pero el orden de los clientes, que es lo que decide `enviar`, no cambia.
Antes de cada semilla de la elegida se controla el tiempo: si al terminarla quedarían menos de 2 minutos del límite,
no se empieza.

---

## Estrategia S2, paso a paso

**"El modelo de 2019, sin reentrenar nunca."** Código: `strategies/s2_estatica/recipe.py`.

1. Copia la receta de S1: mismas variables (pasos 1–3), clase, undersampling, modelo (intento 99), número de árboles
   y porcentaje a contactar.
2. Entrena **20 semillas** una sola vez, con 201901–201910 (el reentreno final de la opción A). Como se entrena
   offline, sin límite de tiempo, usa las mismas 20 semillas que la definición de las estrategias.
3. Cada mes predice con esos mismos modelos. Nunca entrena en producción: predecir tarda segundos.

Sirve para responder con datos si conviene reentrenar (ver [por qué S2](#por-qué-una-ventana-de-10-meses-y-por-qué-s2))
y es el respaldo si la elegida falla. No compite en el test de 201910 porque se entrenó con él. Comparte los modelos
guardados con S1 cuando los meses coinciden (el backtest de 201912 de S1 usa estos modelos), así no se entrenan dos
veces.

---

## Estrategia S3, paso a paso

**"La receta de S1, con el modelo elegido mirando 4 meses de 2019, y más rápido si es igual de bueno."**
Código: `strategies/s3_robusta/recipe.py`.

**La diferencia con S1: cuántos meses se miran para elegir.** S1 elige su modelo y su porcentaje mirando un solo mes
(201909), con un margen amplio (el más rápido a menos de 0,003 de AUC del mejor). S3 los elige mirando 4 meses, con 20
semillas por candidato, y acepta un modelo más rápido solo si queda a menos de la variación entre semillas (≈ 0,001).
Si en los 4 meses el intento 99 aguanta, S3 elige el mismo modelo que S1: comparten los modelos y solo difieren en el
porcentaje a contactar.

Todo lo demás es igual a S1: variables (pasos 1–3 de S1), clase, undersampling del 10 % por árbol, reentreno mensual
con los últimos 10 meses con clase, salida. Solo cambia **qué modelo** se usa y **a qué porcentaje** se contacta.

**Offline (solo datos 2019, sin límite de tiempo):**

1. **Candidatos** (de los 100 intentos de Optuna de S1, sin buscar de nuevo). Entran los intentos con AUC a menos de
   0,003 del mejor que ningún otro intento supera a la vez en AUC y en velocidad; si dos tardan casi lo mismo (menos de
   10 % de diferencia), queda el de mejor AUC. Resultaron 5: los intentos 99 (el de S1), 66, 44, 75 y 54 (el mejor de
   la búsqueda), de 105 s a 237 s por semilla en la búsqueda.
2. **Rolling 201906–201909.** Para cada uno de esos 4 meses y cada candidato: 20 semillas entrenadas con los meses que
   había en ese momento (201901 hasta M−2, como en producción) y el promedio de sus scores sobre el mes. Así se juzga
   cada modelo en 4 meses distintos y no en uno solo, y con 20 semillas la suerte de una semilla se promedia.
3. **Elegir el modelo.** Gana el de mayor AUC promedio en los 4 meses. Si uno más rápido queda a menos de la variación
   normal entre semillas (el desvío del AUC de una sola semilla del mejor), gana el más rápido.
4. **Elegir el corte.** Con el modelo ganador, el porcentaje de clientes que maximiza la ganancia promedio de los 4
   meses (el mismo método de S1, pero con 4 meses en vez de uno).
5. **Test 201910, una vez.** El ganador, con 20 semillas entrenadas con 201901–201908: las mismas condiciones del test
   de S1, así las dos estrategias se comparan en el mismo mes que ninguna usó para decidir.

**Producción, cada mes M:** igual que S1 (últimos 10 meses con clase; semillas según la regla de abajo).

### Semillas y tiempo

| | Cuándo corre | Semillas |
|---|---|---|
| **La elegida** (S1 o S3, la que gane el test de 201910) | primero, contra el reloj | todas las que entren hasta escribir la salida (máximo 20) |
| **La otra que reentrena** (S3 o S1) | después de escribir la salida | 3 |
| **S2** | después de escribir la salida (o antes, si la elegida falla) | las 20 de 2019; no entrena |

Ninguna estrategia que reentrena usa menos de 3 semillas, salvo que a la elegida no le alcance el tiempo (queda un
aviso). Con el modelo rápido (≈ 2 min por semilla en esta máquina) a la elegida le entran ≈ 5. S1 y S3 comparten
modelos guardados cuando usan la misma configuración.

Pendiente: si S3 agrega un **porcentaje que se adapta a cada mes**: contactar a quien tenga más de 2,5 % de chance real de ser BAJA+2 (con ese
valor la ganancia esperada de un contacto es cero), pasando el score a chance con la fórmula del undersampling y la parte
de BAJA+2 entre las bajas. Se probaría en el mismo rolling, con los mismos modelos.

---

## Almacenamiento

Todo se calcula una sola vez y se guarda; lo que ya está, se lee.

```
store/
├── historia/
│   ├── crudo/<yyyymm>.parquet      cada mes tal como llegó (+ .json con el hash del archivo de origen)
│   ├── esquema.json                columnas y tipos de referencia (2019)
│   └── clases.parquet              clase_ternaria de cada cliente y mes
├── referencia/calidad.json         tramos del PSI y "variación normal" de cada variable (2019)
├── features/fe_v1/
│   ├── arreglado/<yyyymm>.parquet  paso 1
│   ├── preparado/<yyyymm>.parquet  paso 2
│   └── final/<yyyymm>.parquet      paso 3 (lo que lee LightGBM)
├── modelos/us10_v1/<meses>_<hash>/semilla_<k>.txt   modelos de LightGBM (+ .json con tiempo y filas)
├── scores/<estrategia>/<yyyymm>.parquet             score y enviar de cada cliente
├── offline/s1_us10/optuna.db       búsqueda de Optuna (si se corta, sigue)
├── pipeline.sqlite                 corridas, pasos (avance en vivo), alertas, archivos procesados, perfil de
│                                   variables, predicciones, ganancia real, curvas, importancia
└── logs/pipeline.log
```

- **Parquet por mes**: cada mes se escribe una vez y no se toca más. Para el mes nuevo solo se leen los dos anteriores.
- **SQLite**: viene con Python, y el dashboard la lee mientras el pipeline escribe.
- Toda escritura es atómica (archivo temporal + renombre): un corte no deja archivos a medio escribir.
- Si cambia la receta de variables, el pipeline se detiene en vez de mezclar archivos viejos y nuevos
  (`store/features/fe_v1/receta.json`).

---

## Dashboard

Cada pestaña empieza con una línea que dice para qué sirve. Los resultados de los chequeos usan los términos
estándar: Passed, Warning, Critical, Blocked (el mes no se procesó), Not run.

Se abre solo con `run` y `train` (o con `main.py dashboard`). Desde la pestaña Ejecución también se puede procesar
un mes (lanza `main.py run input/<yyyymm>.csv`). La pestaña Ejecución se actualiza cada 2 segundos y el
resto cada 10, así el resultado de un mes aparece al terminar la corrida.

| Pestaña | Qué muestra |
|---|---|
| Ejecución | estado de cada mes (✓ procesado, ✗ falló, ⟳ procesando, ○ sin procesar); selector de los meses de `input/`. Un mes procesado muestra quién escribió la salida, en cuántos minutos, y la tabla de chequeos (resultado, qué se encontró, qué se decidió). Un mes nuevo se puede procesar con un botón: muestra el paso en curso (y qué semilla se entrena), el reloj hasta la salida y los avisos a medida que aparecen. Un mes que no se puede procesar (faltan meses anteriores, nombre inválido) muestra el error. Detalle técnico de los pasos, en un desplegable |
| Calidad de datos | variables rotas y con PSI alto mes a mes; para el mes elegido, por cada chequeo: qué pasó y cómo se abordó, con la lista de variables (rotas, con más vacíos, con cambio fuerte, si son en pesos y si están entre las 20 más importantes) |
| Estrategias | qué es cada estrategia; ganancia y AUC reales por mes de S1, S2 y S3; curva de ganancia de un mes con el porcentaje usado; coincidencia entre las listas |
| Resultados | qué se entregó cada mes (estrategia de la salida, contactados) y su ganancia real cuando se conoce (M−2), con la de las otras estrategias para comparar, la mejor del mes, los BAJA+2 y la ganancia ideal; aparte, los meses de prueba 2019 |
| Modelo | para auditar el modelo: definición offline de S1 (hiperparámetros, estabilidad, curva del corte, test por semilla); modelos de cada mes; variables más importantes |
| Metodología | el diagrama de los pasos de cada mes y qué hace cada uno; qué mes se usa para qué; por qué tres estrategias; qué decide cada chequeo |

**Qué se sabe en el día** (sin clase): cuántos clientes se contactan, alertas, drift, coincidencia entre estrategias.
**Qué se sabe dos meses después** (con clase): ganancia y AUC reales, curva de ganancia. **Para decidir si reentrenar
o cambiar la elegida**: la ganancia real de S1, S2 y S3 mes a mes, y si el máximo de la curva se aleja del
porcentaje usado.

---

## Tiempos y memoria

Medido en esta máquina (Mac M3, 8 núcleos, 24 GB), con los datos reales.

**Una sola vez (offline):**

| Paso | Tiempo | Memoria máxima |
|---|---|---|
| `setup` (historia 2019: 1.563.565 filas, 154 columnas + perfil) | ≈ 30 s | 2,9 GB |
| Variables de 201901–201912 (tres capas por mes) | ≈ 6 min (≈ 30 s por mes) | |
| Optuna, 100 intentos (201901–201908 → 201909) | 5,5 h (≈ 3,3 min por intento) | 7,3 GB residente (12,3 GB de pico total) |
| Corte y test, 20 semillas | 65 min (≈ 3,2 min por semilla con 8 meses) | |
| S2: modelos con 201901–201910 | ≈ 3,5 min por semilla | |
| Backtest 201911 y 201912 | ≈ 18 min (entrena los modelos de 201901–201909) | |
| **Total `main.py train`** (con el modelo anterior de S1, sin S3) | **≈ 7,2 h** (se puede cortar y relanzar: sigue desde donde quedó) | |

Pendiente de medir en el próximo `train`: el corte y el test de S1 con el intento 99, las 20 semillas de S2 y el rolling
de S3 (5 candidatos × 4 meses × 20 semillas: ≈ 11 h con la máquina libre). La búsqueda de Optuna no se repite.

**Cada mes (`main.py run`)**. Medido **con las reglas anteriores** (S1 con el intento 54, 2 semillas, el reloj
hasta el final de la corrida). Se vuelve a medir después del `train` con el modelo rápido:

| Mes | Total | Variables | S1: 2 semillas (10 meses, ≈ 1,3 M filas) | S2 | Memoria máxima |
|---|---|---|---|---|---|
| 202001 | 9,2 min¹ | 30 s | 488 s | 17 s | 6,5 GB |
| 202002 | 9,2 min | 30 s | 490 s | 12 s | 6,6 GB |
| 202003 | 9,2 min | 32 s | 489 s | 13 s | 6,5 GB |
| 202004 | 9,0 min | 31 s | 477 s | 12 s | 6,6 GB |
| 202005 | 8,6 min | 31 s | 458 s | 12 s | 7,1 GB |
| 202006 | 9,4 min | 34 s | 503 s | 12 s | 6,9 GB |

Leer el archivo, chequearlo, agregarlo a la historia, calcular clases y medir la ganancia real toma ≈ 5 s en total.
Casi todo el tiempo es el entrenamiento de S1: una semilla con 10 meses tarda entre 3,5 y 4,5 minutos.

**Por qué eran 2 semillas (reglas anteriores, intento 54):** con 3 el mes queda en ≈ 13–14 min, al borde del límite (en 202001, configurado con 3, el control
de tiempo no empezó la tercera porque no iba a terminar a tiempo); con 5 serían ≈ 20 min. Con 2 el mes termina en ≈ 9 min,
con margen para una máquina más lenta. Promediar muchas semillas ayuda poco con estos hiperparámetros: en el test de
201910, una semilla gana en promedio 287,0 M y el promedio de 20 semillas, 290,3 M.

**En Linux (Ubuntu 24.04 en una máquina virtual de 8 núcleos y 16 GB, sin entorno virtual):** se reprocesó 202006 sobre
una copia del store. El mes terminó en **8,1 min** con 7,8 GB de memoria máxima. Ahí todo va más lento (variables 74 s,
una semilla 371 s), así que el control de tiempo entrenó **1 semilla** en vez de 2: la segunda habría terminado a los
≈ 14,5 min, después del corte de 13 min (15 menos 2 de reserva). Con 1 semilla, el 99,4 % de los clientes quedó con el
mismo `enviar` que en la Mac con 2. Es decir: en una máquina más lenta el pipeline sigue entrando en los 15 minutos,
promediando menos semillas.

¹ Configurado con 3 semillas; el control de tiempo cortó en 2 (ver arriba). Después se reprocesó con `--force`
(con los modelos ya guardados tardó 1,0 min; el tablero muestra esa última corrida, marcada "reproceso").

---

## Cómo agregar una estrategia

1. Crear `strategies/s3_<nombre>/recipe.py` con una clase que herede de `Strategy` (`strategies/base.py`) y defina
   `train_months`, `backtest_months` y `offline_steps`.
2. Agregarla en `strategies/__init__.py` (REGISTRY) y en `config/settings.py` (`strategies`; `champion` si pasa a
   decidir la lista).
3. Correr `main.py train`: solo se ejecutan los pasos nuevos (lo demás se reutiliza).
