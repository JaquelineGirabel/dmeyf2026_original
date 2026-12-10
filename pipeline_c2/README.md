# Pipeline de churn — Competencia 2

Pipeline productivo que procesa, mes a mes, el archivo de clientes de un banco y genera:

1. **La lista para marketing**: `output/churn_<yyyymm>.csv`, con `numero_de_cliente`, `probabilidad` y `enviar`
   (1 = se contacta al cliente con la campaña de retención, 0 = no), más `posicion` (orden por score) y `estrategia`.
2. **El reporte de seguimiento** (dashboard): acumulativo, muestra todos los meses procesados y se actualiza solo
   mientras corre cada mes.

Cada mes la lista tiene que estar lista en **15 minutos como máximo**, desde que se copia el archivo en `input/`.

Corren **tres estrategias**:

| Estrategia | Qué es | Cuándo genera la salida |
|---|---|---|
| **Completa** | la receta más elaborada: más variables, modelo y corte elegidos por ganancia en 4 meses de 2019, tratamiento de las variables rotas del mes | es la **principal** por defecto |
| **Base** | la receta simple: modelo y corte elegidos en un solo mes de 2019 | es la principal si en los últimos 3 meses medidos le ganó a la Completa por más de 5 M por mes en promedio |
| **Fallback** | la receta de la Base, entrenada una sola vez con 2019 y nunca reentrenada | escribe primero una salida provisoria (≈ minuto 2); queda si la principal falla, se queda sin memoria o no termina a tiempo |

La **principal del mes** es la única que corre contra el reloj y genera la lista. El mes termina al escribir la salida;
las otras predicen el mismo mes solo a pedido (botón «Comparar estrategias» o `main.py comparar`), para
compararlas en el reporte y para la regla de cambio de principal (ver [qué estrategia genera la salida](#qué-estrategia-genera-la-salida-cada-mes)).

En el código, cada estrategia es una carpeta de `strategies/` con su nombre interno: `base`, `completa` y `fallback`.
Hay otras cuatro definidas que no corren (S3, S4, S5 y S7), archivadas en `strategies/descartadas/` (ver
[estrategias que no corren](#estrategias-que-no-corren)).

---

## Índice

1. [Instalación](#instalación)
2. [Uso](#uso)
3. [Estructura](#estructura)
4. [Qué mes se usa para qué](#qué-mes-se-usa-para-qué)
5. [Por qué una ventana de 10 meses y por qué la Fallback](#por-qué-una-ventana-de-10-meses-y-por-qué-la-fallback)
6. [Qué estrategia genera la salida cada mes](#qué-estrategia-genera-la-salida-cada-mes)
7. [Flujos (DAG) y qué decide cada chequeo](#flujos-dag-y-qué-decide-cada-chequeo)
8. [Estrategia Base, paso a paso](#estrategia-base-paso-a-paso)
9. [Estrategia Fallback, paso a paso](#estrategia-fallback-paso-a-paso)
10. [Estrategia Completa, paso a paso](#estrategia-completa-paso-a-paso)
11. [Semillas y tiempo](#semillas-y-tiempo)
12. [Estrategias que no corren](#estrategias-que-no-corren)
13. [Almacenamiento](#almacenamiento)
14. [Dashboard](#dashboard)
15. [Tiempos y memoria](#tiempos-y-memoria)
16. [Cómo agregar una estrategia](#cómo-agregar-una-estrategia)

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

# Volver atrás: sacar de la historia un mes y los posteriores (sin --confirmar solo muestra qué borraría)
.venv/bin/python main.py deshacer 202007 --confirmar [--borrar-input]

# Estrategias de comparación de un mes ya procesado (opcional; lo mismo que el botón del dashboard)
.venv/bin/python main.py comparar 202007

# Detener la ejecución en curso (lo mismo que el botón «Detener» del dashboard)
.venv/bin/python main.py detener
```

Quien clona el repositorio no necesita los pasos 0 a 2: la historia y los resultados del train ya están incluidos
(ver [qué se sube](#repositorio-qué-se-sube)). Alcanza con `main.py train`, que solo recalcula las variables.

- `run` sin argumentos procesa, en orden de mes, todos los archivos de `input/` que todavía no se procesaron; los que
  no tienen un mes reconocible en el nombre se ignoran con un aviso. El nombre sigue la misma regla que `foto_mes`:
  `202007.csv` y también `2020-07.csv`, `07-2020.csv`, `072020.csv`, `2020_07.csv`, etc. (ver la tabla de chequeos).
  `run input/202003.csv` procesa uno solo. `--force` reprocesa un archivo ya procesado o reemplaza un mes cargado
  desde otro archivo. `--sin-dashboard` no abre el navegador.
- **Otra versión de un mes ya procesado.** Si se cambia `input/202007.csv` por otro archivo, el dashboard marca el
  mes con ↻ y ofrece **Reemplazar** (equivale a `run input/202007.csv --force`). Se descartan las variables,
  predicciones y salida del mes calculadas con la versión anterior, la medición real de M−2 (su clase depende de qué
  clientes aparecen en M) y los modelos entrenados con M−2 o posteriores. Solo se puede si la historia no tiene
  meses posteriores.
- **Volver a empezar desde un mes** (por ejemplo, reprocesar 202007 con 202008 ya procesado). Sacar los archivos de
  `input/` no alcanza: los meses siguen en la historia. `deshacer 202007` deja el pipeline como si 202007 y los
  posteriores nunca se hubieran procesado: borra de la historia esos meses, sus variables, predicciones, mediciones
  desde 202005, modelos entrenados con esos meses, `output/churn_<mes>.csv` y el registro de sus ejecuciones (pasos y
  alertas), así el dashboard no muestra nada de ellos. Queda solo la ejecución de deshacer, con el detalle de lo que se
  borró. `--borrar-input` borra también sus archivos de `input/` (sin él, vuelven a figurar sin procesar). No toca
  2019 ni las estrategias del train, y no corre si hay otra ejecución en curso. Desde el dashboard: pestaña Ejecución,
  desplegable **Volver atrás** (elegir el mes, confirmar; equivale a `--confirmar --borrar-input`).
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

**Meses rotos para probar los chequeos** (12 variantes de 202007 y 202008: formato, variables rotas, unidades, mes
desactualizado, clientes faltantes; cada una con un `QUE_TIENE.md` y un protocolo de prueba en `LEEME.md`):

```bash
.venv/bin/python tools/romper_meses.py --permitir-meses-de-clase      # -> ../meses rotos/ (≈ 30 s)
```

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
├── main.py           el único comando: setup | train | run | deshacer | detener | dashboard | dag
│                     (lee input/, llama al orquestador, abre el dashboard)
├── orchestrator.py   el DAG: orden de los pasos, qué hacer si falla un chequeo, seguir después de un corte
├── README.md
├── requirements.txt
│
├── data/             el archivo crudo de la competencia (competencia_02_crudo.csv.gz; no va a git)
├── config/           rutas, hilos, memoria, semillas, estrategias activas, principal y regla de cambio
├── ingestion/        leer input/<yyyymm>.csv, chequear el archivo, agregarlo a la historia, clases
├── quality/          columnas, faltantes, variables rotas, PSI → alertas
├── features/         arreglo de variables rotas, percentil de las variables en pesos, lags y deltas
├── modeling/         LightGBM (undersampling, semillas, dataset armado mes a mes) + Optuna (solo offline)
├── strategies/
│   ├── core.py       lo que toda estrategia tiene que definir (y la maquinaria común: semillas, caché de modelos)
│   ├── runner.py     correr una estrategia sobre un mes, elegir la principal, escribir la salida, backtest
│   ├── selection.py  la regla que decide la principal del mes
│   ├── base/         Base: recipe.py + params.json (escrito por la definición offline)
│   ├── completa/     Completa: recipe.py, rolling.py (búsqueda, candidatos, rolling, elección y test) + params.json
│   ├── fallback/     Fallback: recipe.py + params.json (copia la receta de la Base)
│   └── descartadas/  S3, S4, S5 y S7: código y params.json archivados (el pipeline no los carga)
├── evaluation/       curva de ganancia, AUC, métricas reales del mes M−2, cierre del mes
├── storage/          dónde vive todo lo calculado (parquet por mes + SQLite)
├── dashboard/        app de Streamlit (solo lee storage) + launcher que lo abre
├── tools/            make_inputs.py, romper_meses.py, preparar_subida.py, setup.sh
└── input/  output/  store/       (datos de ejecución; ver qué se sube al repositorio)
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
| Búsqueda de hiperparámetros (Optuna; una para la Base y otra para la Completa): entrena | 201901 – 201908 |
| Búsqueda: valida (AUC, número de árboles) | 201909 |
| Modelo y porcentaje a contactar de la Base (20 semillas) | 201909 |
| Modelo y porcentaje a contactar de la Completa (rolling, 15 semillas por candidato y mes) | 201906 – 201909 |
| Test de la Base y de la Completa: un mes que nadie usó para decidir (20 semillas, entrenadas con 201901–201908) | 201910 |
| Modelo de la Fallback (20 semillas) | 201901 – 201910 |
| Backtest (ver abajo) | 201911, 201912 |

### En producción: cada mes M (la lista en ≤ 15 minutos)

| Mes | Uso |
|---|---|
| M | se predice (solo datos crudos, sin clase) |
| M−1, M−2 | historia para calcular lags y deltas de M |
| M−2 | ya tiene clase completa: (a) ganancia y AUC reales de lo que se predijo para él, que entran en la elección de la principal; (b) último mes del entrenamiento de la Base y la Completa |
| M−11 … M−2 | los 10 meses con los que se reentrenan la Base y la Completa |

Mes por mes:

| Llega | Base y Completa entrenan con (10 meses) | Predice | Se mide la ganancia real de |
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

La Fallback entrena siempre con 201901–201910 (no reentrena).

**Los meses 202001–202006 se procesan antes de la clase**, de a uno, como si fueran los meses reales: son el ensayo
del pipeline. Cada uno queda en la historia y sirve para los lags de los meses siguientes, para medir la ganancia
real dos meses después y para el reentreno mensual. **Nunca se usan para elegir hiperparámetros, el porcentaje a
contactar ni la receta**: eso se fija con 2019.

### Backtest: ganancia real desde el primer mes

El reporte muestra la ganancia real de un mes dos meses después de predecirlo. La primera predicción del pipeline es
202001, así que sin ayuda la primera ganancia real aparecería recién con 202003. Para no tener esa parte vacía, en
`train` se predicen 201911 y 201912 **como si el pipeline ya hubiera estado funcionando**: con modelos entrenados solo
con meses anteriores (201911 con 201901–201909; 201912 con 201901–201910). Cuando llega 202001, 201911 tiene clase y
el reporte muestra cuánto habría ganado esa lista; con 202002, lo mismo para 201912. Usa solo datos 2019 y en el
reporte figuran como "meses de prueba 2019". La Fallback no predice 201911: su modelo usa 201910, cuya clase recién
se conoce en 201912. Estos meses también cuentan para la elección de la principal.

---

## Por qué una ventana de 10 meses y por qué la Fallback

**La preocupación.** Los hiperparámetros solo pueden elegirse con 2019. Si una estrategia se reentrena con los
últimos 10 meses, en 202009 aprende casi solo de 2020, con hiperparámetros elegidos en otro año.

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

**Cómo se controla que no salga mal: la Fallback.** La Fallback es el modelo de 2019 sin reentrenar nunca: conserva
los hiperparámetros *y* los patrones de 2019. La Base conserva los hiperparámetros pero aprende los patrones de nuevo
cada mes. El dashboard muestra la ganancia real de las dos, mes a mes: si reentrenar con hiperparámetros de 2019 sobre
datos de 2020 empeora las cosas, la Base queda por debajo de la Fallback. Además, después de la búsqueda se revisa
que los mejores intentos de Optuna estén cerca entre sí (si lo bueno aparece en una zona amplia de hiperparámetros, y
no en un único punto, es más probable que sirva en otro año). La Fallback es también la red de seguridad: si la
principal falla, o no le alcanza el tiempo para ninguna semilla, la lista sale de su modelo.

La consigna lo permite así: "se puede reentrenar dentro del pipeline mes a mes, siempre que se respete el límite de
tiempo", con las estrategias definidas con 201901–201912.

---

## Qué estrategia genera la salida cada mes

Cada mes, después de medir la ganancia real de M−2, el paso `elegir_principal` (`strategies/selection.py`) decide
cuál es la **principal**: la que entrena contra el reloj y genera la lista.

```mermaid
flowchart LR
    M["Llega el mes M<br>(se mide la ganancia real de M−2)"] --> Q1{"Últimos 3 meses medidos:<br>¿la Base tiene mayor ganancia promedio<br>(por más de 5 M por mes si la Completa también está medida)?"}
    Q1 -- sí --> B[Principal: Base]
    Q1 -- no --> C[Principal: Completa]
    B --> Q2{"¿La principal terminó antes del límite,<br>sin fallar y sin quedarse sin memoria?"}
    C --> Q2
    Q2 -- sí --> OK[Salida con la principal]
    Q2 -- no --> F["Queda la salida de la Fallback<br>(escrita antes de empezar la principal)"]
```

- Se toman los últimos 3 meses con ganancia real medida. Compiten las estrategias que reentrenan (Base y Completa;
  la Fallback no compite) que tienen ganancia medida en esos 3 meses: se comparan en los mismos meses porque la
  ganancia cambia mucho de un mes a otro.
  - **Las dos medidas:** la principal es la Base si le ganó a la Completa por más de 5 M por mes en promedio; si no,
    la Completa.
  - **Una sola medida:** la principal es esa.
  - **Ninguna, o menos de 3 meses medidos:** la Completa.
- **En cualquiera de los dos casos**, la Fallback predice primero y escribe una salida provisoria (≈ 1 min, sin
  entrenar). Si la principal falla, se queda sin memoria o no termina antes del límite, esa es la salida.
- La principal entrena todas las semillas que entran en el tiempo. Las otras predicen solo a pedido, con el botón
  «Comparar estrategias» (la que reentrena, con 3 semillas). Un mes sin ese cálculo no tiene ganancia
  real de la otra estrategia.
- La decisión y sus números quedan en el mensaje del paso (por ejemplo: "Principal: Completa. Base − Completa en
  2020-04, 2020-05, 2020-06: −4,2 M por mes en promedio (umbral 5 M)") y en la pestaña Estrategias del dashboard.

**Por qué la Completa por defecto.** Con datos de 2019 gana o empata en todo lo medido:

| | 2019-06 | 2019-07 | 2019-08 | 2019-09 | Test 2019-10 (por semilla) |
|---|---|---|---|---|---|
| Base | 239,3 M | 299,7 M | 195,6 M | 255,2 M | 286,5 ± 4,4 M |
| Completa | 253,2 M | 310,8 M | 208,1 M | 252,3 M | 292,7 ± 4,5 M |

(2019-06 a 2019-09: rolling, promedio de 20 semillas para la receta de la Base y 15 para la Completa.)

**Por qué 5 M por mes.** Cada modelo se entrena con una *semilla*, el número que fija el azar del entrenamiento (por
ejemplo, qué clientes entran en cada árbol con el undersampling). Si se entrena la misma estrategia con otra semilla,
la ganancia del mes cambia. Con las predicciones por semilla del rolling de 2019 se simuló la producción 1.000 veces
(3 semillas de la Base y 4 de la Completa, sorteadas): la diferencia de ganancia entre las dos en un mismo mes se movió
entre 4,6 y 5,2 M solo por las semillas. Una ventaja de 5 M o menos puede ser azar; mantenida durante 3 meses, no
(si las dos fueran igual de buenas, la regla cambiaría por azar menos de 1 vez cada 20).

**Qué no se usa para elegir.** No hay ninguna característica del mes (variables rotas, cambio de distribución) que
anticipe cuál de las dos va a ganar: se revisó en 2019-11 a 2020-04 y las diferencias de 2020 (entre −3,6 y +3,5 M)
están dentro del ruido de las semillas. Por eso la regla usa la ganancia real ya medida, que es lo único disponible
el día que llega el mes.

---

## Flujos (DAG) y qué decide cada chequeo

```bash
.venv/bin/python main.py dag      # lista los pasos de cada flujo y la carpeta de cada uno
```

**setup** (una vez): `cargar_historia` → `calcular_clases` → `perfilar_historia`.

**train** (una vez, offline): `variables_historia` → `base_buscar_hiperparametros` → `base_elegir_corte_y_testear` →
`completa_buscar_hiperparametros` → `completa_elegir_candidatos` → `completa_rolling_2019` →
`completa_elegir_modelo_y_corte` → `completa_test_201910` → `fallback_entrenar_modelo` → `backtest_2019`. Con todo
guardado, se reutiliza completo en ≈ 10 s.

**deshacer** (a mano): `borrar_meses` → `calcular_clases`.

**run** (cada mes):

```mermaid
flowchart TB
    subgraph A["A. Validación, historia, medición y elección de la principal (dentro del límite de 15 min)"]
        direction LR
        F[input/yyyymm.csv] --> S1[1. leer_archivo] --> S2[2. chequear_columnas] --> S3[3. chequear_contenido]
        S3 --> S4[4. agregar_a_historia] --> S5[5. calcular_clases] --> S6[6. medir M−2] --> S7[7. elegir_principal]
    end
    subgraph B["B. Predicción (dentro del límite de 15 min)"]
        direction LR
        S8[8. variables_del_mes] --> S9[9. Fallback: salida provisoria] --> S10[10. estrategia principal] --> S11[11. escribir_salida: fin del tiempo límite]
    end
    subgraph C["C. Cierre y comparación opcional (fuera del límite)"]
        direction LR
        S12[12. cerrar_mes: fin del mes] -.-> CMP[comparar: a pedido]
    end
    S5 --> S8
    S7 --> S10
    S11 --> S12
```

Qué hace cada paso:

1. **leer_archivo** (`ingestion/`). Mira el archivo antes de tocar nada: que se llame `<yyyymm>.csv`, que sea el único
   archivo de ese mes, que no se haya procesado ya, que estén en la historia los dos meses anteriores (sin ellos no hay
   lags ni clases) y que no haya meses posteriores. Controla el encabezado (separador coma, que exista) y lo lee con
   exactamente esas columnas: las filas con más o menos campos se apartan. Se queda solo con las filas del mes del
   nombre y con una fila por cliente.
2. **chequear_columnas** (`quality/`). Compara las columnas con las de 2019: las que faltan se crean vacías, las que
   sobran se ignoran, y los valores que no son números (o con decimales en una columna entera) quedan vacíos. Busca
   además columnas que llegaron con los nombres intercambiados, comparando cada cliente con el mes anterior.
3. **chequear_contenido** (`quality/`). Busca variables rotas (un solo valor para todos los clientes), variables con
   muchos más vacíos que en 2019 y variables cuya distribución cambió fuerte contra 2019 (PSI). Solo avisa: los
   arreglos los hace el paso 8.
4. **agregar_a_historia** (`ingestion/`). Guarda el mes en `store/historia/crudo/<yyyymm>.parquet`. Desde acá el mes
   forma parte de la historia.
5. **calcular_clases** (`ingestion/`). Con el mes nuevo, el mes M−2 ya tiene su clase completa (se sabe si cada
   cliente se fue o siguió). Recalcula `clase_ternaria`.
6. **medir_meses_con_clase** (`evaluation/`). Para cada predicción guardada de M−2: ganancia y AUC reales de cada
   estrategia. Es lo que el reporte muestra "dos meses después".
7. **elegir_principal** (`strategies/`). Con la ganancia real de los últimos 3 meses medidos (incluido M−2), decide la
   principal del mes ([la regla](#qué-estrategia-genera-la-salida-cada-mes)) y ordena los pasos siguientes: la
   principal, contra el reloj. Si este paso falla, queda la Completa, con un aviso.
8. **variables_del_mes** (`features/`). Prepara las variables del mes nuevo: arregla las rotas (valor del mes
   anterior), agrega el percentil del mes de las variables en pesos y calcula lags y deltas leyendo M−1 y M−2 ya
   guardados (≈ 1 min, para las recetas de las dos estrategias que reentrenan).
9. **estrategia_fallback** (`strategies/`). La Fallback predice con su modelo de 2019, sin entrenar (≈ 1 min), y
   escribe `output/churn_<yyyymm>.csv`. Desde acá siempre hay una salida válida (≈ minuto 2).
10. **estrategia principal** (`strategies/` + `modeling/`). Reentrena con los últimos 10 meses con clase todas las
    semillas que entren en el tiempo, predice el mes y marca `enviar = 1` para su porcentaje de clientes. Corre en un
    proceso aparte, que el pipeline vigila cada medio segundo: si a falta de 30 s para el límite sigue entrenando, o si
    la memoria libre de la máquina baja del 5 %, lo termina; si el sistema operativo lo mata por falta de memoria, la
    ejecución sigue. En los tres casos queda una alerta grave y la salida es la de la Fallback.
11. **escribir_salida**. Reemplaza la salida con la lista de la principal, si terminó. **Acá para el reloj de 15
    minutos.**
12. **cerrar_mes** (`evaluation/`). Registra el archivo como procesado y controla que la salida se haya entregado en
    15 minutos. **El mes termina acá** y se puede procesar el siguiente.

**comparar** (opcional, a pedido: botón «Comparar estrategias» del mes procesado, o
`main.py comparar <yyyymm>`). Fuera del reloj, cada estrategia que todavía no predijo el mes (la que no fue principal,
y la principal si no terminó) entrena 3 semillas y predice, en un proceso aparte y con un límite de 30 minutos por
estrategia; reutiliza las semillas que ya estaban entrenadas. No modifica la salida. Sirve para compararla en el
reporte y para la regla del paso 7: sin este cálculo, ese mes solo tiene ganancia medida de la principal. Se detiene con «Detener».

El paso 8 no depende de los pasos 6 y 7: necesita solo el paso 5. Los pasos 6 y 7 tardan menos de un segundo. Cada
paso escribe su estado en la base y el dashboard lo muestra en vivo (el mismo diagrama está en la pestaña
Metodología).

| Chequeo | Decisión |
|---|---|
| El nombre no es `<mes>.csv` con el mes en un formato estándar: `202007.csv` (el de la consigna), `072020.csv`, `2020-07.csv`, `2020_07.csv`, `07-2020.csv`, `07_2020.csv`, `2020-07-01.csv`, `20200701.csv`; extensión `.csv` o `.CSV` | con otro formato aceptado: se toma el mes, aviso. Sin mes reconocible (`agosto.csv`, `202007 (1).csv`, `01-07-2020.csv`): se detiene (el dashboard no lo ofrece; `run` sin archivo lo ignora) |
| Más de un archivo en `input/` para el mismo mes (`202007.csv` y `2020-07.csv`) | se detiene: dejar uno solo (el dashboard marca el mes con !) |
| El archivo ya se procesó | se detiene (salvo `--force`) |
| Ya hay meses posteriores en la historia | se detiene (ver `deshacer`) |
| El mes ya está en la historia, cargado desde otro archivo | se detiene; el dashboard ofrece **Reemplazar** (`--force`) |
| Faltan M−1 o M−2 en la historia | se detiene: primero deben procesarse |
| El encabezado tiene una sola columna | se detiene: el separador no es coma (dice cuál parece) |
| La primera fila son datos | se detiene: el archivo no tiene encabezado |
| Nombre de columna con otras mayúsculas o espacios (` Cliente_Edad`) | se toma como la columna de 2019, aviso |
| Una columna aparece dos veces en el encabezado | se usa la primera, aviso |
| Filas con más o menos campos que el encabezado (comas decimales sin comillas, filas cortadas) | hasta el 1 % de las filas: van a `store/cuarentena/<mes>_lineas.csv`, **grave**, el mes sigue; más del 1 %: se detiene |
| `foto_mes` en otro formato estándar: `2020-07`, `2020/07`, `07-2020`, `07/2020`, `072020`, `2020-07-01`, `20200701` (año 2000–2099, mes 1–12) | se convierte a `202007`, aviso. No se aceptan formatos ambiguos o raros (`01/07/2020`, `2020.07`, `jul-2020`): esas filas cuentan como de otro mes |
| `foto_mes` trae otros meses además de M | se quedan las filas de M, aviso |
| `foto_mes` no trae M | se detiene, con los meses que trae |
| Número de cliente inválido (vacío, texto, con decimales, no positivo) | la fila va a `store/cuarentena/<mes>.csv` con su motivo, **grave**; el mes sigue (se detiene solo si no queda ninguna fila) |
| Número de cliente en notación científica (`4.8e+07`) | se convierte a entero; aviso con cuántos no estaban el mes anterior (pueden haber perdido dígitos) |
| Clientes repetidos | se queda la primera fila de cada cliente, aviso |
| Falta una columna original | se crea vacía, aviso (grave si es de las 20 más importantes del modelo) |
| Sobra una columna | se ignora, aviso |
| Valores no numéricos (o infinitos) en una columna numérica | quedan vacíos, aviso |
| Valores con decimales en una columna entera en 2019 (`3.5` en `cproductos`; `3.0` sirve) | quedan vacíos (no se redondean), aviso |
| Dos columnas con los nombres intercambiados (cada una se parece más a la otra del mes anterior que a sí misma; muestra de 30.000 clientes, correlación de rangos; contra M−2 si la variable está rota en M−1) | aviso (grave si alguna es de las 20 más importantes); no se corrigen. Calibrado con 201901–202006: brecha real máxima 0,005; intercambios simulados 0,08–0,68; umbral 0,05 |
| Variable rota (un solo valor en el mes) | aviso (grave si es de las 20 más importantes); todas las estrategias la arreglan con el valor del mes anterior y la Completa además entrena el modelo del mes sin ella ni sus deltas |
| Faltantes inesperados (10 puntos más que el máximo de 2019) | aviso; LightGBM maneja los vacíos |
| PSI > 0,25 contra 201901–201910 | aviso; las variables en pesos se usan también como percentil del mes, que no depende de la inflación |
| A la principal no le alcanza el tiempo para 3 semillas | sigue con las que entrenó, aviso |
| La principal falla, no entrena ninguna semilla, llega a 30 s del límite o la memoria libre baja del 5 % | se la termina; queda la salida de la Fallback, grave |
| El sistema operativo mata a la principal (falta de memoria) | la ejecución sigue; queda la salida de la Fallback, grave |
| Se detiene la ejecución (botón o `main.py detener`) | el paso en curso y la ejecución quedan detenidos; el mes se puede reprocesar o deshacer |
| El proceso de la ejecución desaparece (lo mató el sistema, se apagó la máquina) | al abrir el dashboard o correr cualquier comando, la ejecución se cierra como error, grave; el mes se puede reprocesar o deshacer |
| Falla otra estrategia | aviso; la salida ya estaba escrita |
| La salida se entrega después de los 15 minutos | grave |

Cada paso es reutilizable: si lo que produce ya está guardado, no se recalcula. Si una ejecución se corta a la mitad,
volver a lanzarla sigue desde donde quedó (por ejemplo, las semillas ya entrenadas se leen de disco).

**Detener una ejecución.** El botón «Detener» del dashboard (o `main.py detener`) manda la señal de terminar al
proceso de la ejecución y al de la estrategia que esté entrenando; si a los 20 s siguen vivos, los fuerza. Cada ejecución
guarda el número de su proceso (`runs.pid`): si ese proceso ya no existe, la ejecución se cierra como error con el
motivo «terminó de forma inesperada», y el deshacer y el reproceso vuelven a estar disponibles. Una ejecución anterior
a este cambio que quedó en curso (sin número de proceso) se cierra con el botón o con `main.py detener <número>`.

---

## Estrategia Base, paso a paso

**"Undersampling del 10 % por árbol, con percentil de las variables en pesos, con un modelo rápido, reentrenada cada
mes."** Código: `strategies/base/recipe.py`. Resultado de la definición offline: `strategies/base/params.json`.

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
Para cada variable (ya arreglada y en percentil): su valor del mes anterior (lag1), el de hace dos meses (lag2) y
cuánto cambió (delta1 = hoy − lag1, delta2 = hoy − lag2). Son 152 variables × 5 = 760. Como se calculan sobre el
percentil, un delta dice "cuánto se movió el cliente entre los demás", no "cuántos pesos agregó la inflación". Un
cliente que no estaba ese mes queda vacío.

**Paso 4. Clase a predecir.**
Positivo = BAJA+1 o BAJA+2. La ganancia cuenta solo los BAJA+2: +1.072.500 por cada BAJA+2 contactado, −27.500 por
cualquier otro contacto.

**Paso 5. LightGBM con undersampling del 10 % por árbol.**
Cada árbol usa una parte de los positivos (`bagging_fraction`) y solo el 10 % de esa parte de los CONTINUA
(`bagging_fraction × 0,1`), sorteados de nuevo en cada árbol. Entre todos los árboles, el modelo ve casi todos los
CONTINUA, pero cada árbol tarda mucho menos. Ese ahorro de tiempo es lo que permite reentrenar todos los meses dentro
de los 15 minutos.

**Paso 6. Hiperparámetros, porcentaje a contactar y test (offline, una sola vez, solo datos 2019).**
1. Búsqueda con Optuna, desde cero, con el undersampling fijo en 10 %: 100 intentos (1 modelo por intento),
   entrenando con 201901–201908 y validando en 201909. Puntaje = AUC en 201909; el mismo mes corta el entrenamiento
   cuando el AUC deja de mejorar (early stopping), y eso fija el número de árboles. Se buscan: `num_leaves` (8–256),
   `learning_rate` (0,01–0,3), `min_data_in_leaf` (20–5000), `feature_fraction` (0,1–1) y `bagging_fraction` (0,2–1).
2. Elegir el modelo: no el mejor intento, sino **el más rápido entre los que quedan a menos de 0,003 de AUC del
   mejor**. Una semilla mueve el AUC ≈ 0,001, así que esas diferencias son chicas, y un modelo más rápido deja entrar
   más semillas en los 15 minutos. Con los 100 intentos reales: el mejor es el 54 (AUC 0,94453, 252 hojas, 1.054
   árboles, 237 s por semilla en la búsqueda); el elegido es el **99** (AUC 0,94191, 219 hojas, 482 árboles, 105 s).
3. Porcentaje a contactar: con el modelo elegido se entrenan **20 semillas** con 201901–201908. Se promedian sus
   curvas de ganancia en 201909 (ganancia si se contacta al 0,1 %, 0,2 %, …, 20 % de clientes con más score) y el
   porcentaje donde el promedio es máximo es **el porcentaje a contactar**: 3,2 %.
4. Test: las mismas 20 semillas se aplican a 201910, un mes que la búsqueda nunca vio: 286,5 ± 4,4 M por semilla
   (ensamble de las 20: 289,9 M).
5. Estabilidad: se guardan los 10 mejores intentos, para ver si los hiperparámetros buenos forman una zona o un punto.

**Paso 7. Producción, cada mes M.**
Se reentrenan semillas con los mismos hiperparámetros y número de árboles sobre los últimos 10 meses con clase
completa (M−11 a M−2), se promedian sus scores y se marca `enviar = 1` para el porcentaje de clientes con score más
alto fijado en el paso 6. Cuántas semillas: si la Base es la principal del mes, todas las que entren en el tiempo
(hasta 20); si no, 3, después de escribir la salida (ver [semillas y tiempo](#semillas-y-tiempo)). `probabilidad` es
ese score promedio: por el undersampling está inflado (no es una probabilidad calibrada), pero el orden de los
clientes, que es lo que decide `enviar`, no cambia.

---

## Estrategia Fallback, paso a paso

**"El modelo de 2019, sin reentrenar nunca."** Código: `strategies/fallback/recipe.py`.

1. Copia la receta de la Base: mismas variables (pasos 1–3), clase, undersampling del 10 % por árbol, modelo
   (intento 99), número de árboles y porcentaje a contactar (3,2 %).
2. Entrena **20 semillas** una sola vez, con 201901–201910 (el reentreno final de la opción A). Como se entrena
   offline, sin límite de tiempo, usa las mismas 20 semillas que la definición de las estrategias.
3. Cada mes predice con esos mismos modelos. Nunca entrena en producción: predecir tarda segundos.

Genera la salida si la principal falla o no llega a entrenar ninguna semilla, y sirve para responder con datos si
conviene reentrenar (ver [por qué la Fallback](#por-qué-una-ventana-de-10-meses-y-por-qué-la-fallback)). No compite en
el test de 201910 porque se entrenó con él. Comparte los modelos guardados con la Base cuando los meses coinciden (el
backtest de 201912 de la Base usa estos modelos), así no se entrenan dos veces.

---

## Estrategia Completa, paso a paso

**"La Base con todo lo que se le agregó: más variables, modelo y corte elegidos por ganancia en 4 meses de 2019, y
el modelo de cada mes sin las variables que llegaron rotas."** Código: `strategies/completa/recipe.py` y
`strategies/completa/rolling.py`. Resultado: `strategies/completa/params.json`. Antes se llamaba S6 (`s6_rotas`).

Tiene tres diferencias con la Base:

**1. Variables (receta `fe_v2`).** Cada variable en pesos queda en pesos (nominal) y además se agrega su percentil del
mes como `<variable>_pct`; las dos llevan lags y deltas (≈ 1.125 variables, contra 760 de la Base). El percentil
protege de la inflación pero pierde la magnitud (por ejemplo, "saldo menor a 1.000" significa "cuenta vacía" en
cualquier mes); con las dos, cada árbol usa la que le sirve. *Ejemplo:* `mcuentas_saldo` = 150.000 en 201901 y 230.000
en 202001 (nominal, sube con la inflación); `mcuentas_saldo_pct` = 0,62 en los dos meses si el cliente no cambió su
lugar entre los demás.

**2. Modelo y corte elegidos por ganancia en 4 meses (rolling 201906–201909).** La Base elige mirando un solo mes
(201909). La Completa:

1. **Búsqueda propia** con sus variables (Optuna, 100 intentos, 1 modelo por intento): entrena 201901–201908 y valida
   201909 con AUC, como la de la Base. Mejor intento: 69 (AUC 0,94485).
2. **Candidatos**: los intentos a menos de 0,003 de AUC del mejor que ningún otro supera a la vez en AUC y en
   velocidad. Resultaron 6: 19, 29, 68, 87, 75 y 69.
3. **Rolling 201906–201909**: para cada mes T y cada candidato, **15 semillas** entrenadas con los meses que había en
   ese momento (201901 hasta T−2, como en producción). Así cada modelo se juzga en 4 meses distintos y no en uno solo.
   Son 15 semillas y no 20 para que entre en el tiempo: con 1.125 variables cada modelo tarda 1,3–1,4 veces uno de la
   Base.
4. **Modelo**: el de mayor ganancia promedio por mes (cada candidato en el porcentaje donde su curva es máxima),
   siempre que su AUC no quede peor que el del mejor por más que la variación entre semillas (el AUC controla). Ganó el
   **intento 19**, el candidato más rápido y el de mayor AUC en el rolling: 256,1 M por mes.
5. **Corte**: el porcentaje que maximiza la ganancia promedio de los 4 meses: **3,4 %**.
6. **Test 201910**, una vez, en las mismas condiciones que la Base (20 semillas entrenadas con 201901–201908):
   **292,7 ± 4,5 M por semilla** (Base: 286,5 ± 4,4 M), AUC 0,92419.

**3. Variables rotas del mes que se predice.** Cuando el mes M tiene variables rotas, el modelo de M se entrena y
predice sin las columnas que usan el valor roto: la variable, sus deltas (M − M−1 y M − M−2) y, si es en pesos,
también su percentil y los deltas del percentil. Se quedan sus lags (los valores de M−1 y M−2, que son reales).
*Ejemplo:* si en 201910 `mcomisiones` llega en 0 para todos, el modelo de 201910 no tiene `mcomisiones`,
`mcomisiones_delta1`, `mcomisiones_delta2` (ni las de `mcomisiones_pct`), y sí tiene `mcomisiones_lag1` y
`mcomisiones_lag2`. En los meses de entrenamiento, una variable que se rompió en un mes pasado sigue con el arreglo
de siempre (el valor del mes anterior). Si M no tiene rotas, el modelo usa todas las variables.

Por qué (prueba de 2026-12-07, 10 semillas, 201906–201909): se rompieron en el mes a predecir las 3 y las 6 variables
más importantes (en 0 para todos):

| Tratamiento | 3 rotas: pierde por mes | 6 rotas: pierde por mes |
|---|---|---|
| Sin tratar | 31 M | 70 M |
| Copiar el valor del mes anterior (lo que hace la Base) | 14 M | 26 M |
| Lo anterior + deltas vacíos | 14 M | 27 M |
| **Entrenar sin ellas (Completa)** | **3 M** | **2 M** |

La prueba rompe las variables más importantes: es un caso extremo. Las roturas reales de 2019 y 2020 son sobre todo
de márgenes, comisiones y descuentos, que pesan menos: en 2020-02 se rompieron 6 variables de descuentos, ninguna
entre las 50 más importantes, y el tratamiento no cambió el resultado. Funciona como un seguro: no cuesta nada en los
meses sanos y protege del caso grave. En el test 201910 dejó afuera 69 columnas (14 variables rotas).

**Producción, cada mes M:** últimos 10 meses con clase (M−11 … M−2), sin las rotas de M. Calcular sus variables agrega
≈ 30 s por mes, y cada semilla tarda ≈ 150 s (≈ 1,5 veces una de la Base).

**Cómo se calculó.** La búsqueda de hiperparámetros se hizo para S4, que tiene las mismas variables: como valida
201909, que no tiene rotas, es exactamente la de la Completa, y quedó guardada como suya (`store/offline/completa/`
y la tabla `offline`). En los meses del rolling sin rotas (201907–201909) su modelo es exactamente el de S4, así que
se copiaron esas predicciones (verificado: idénticas a entrenarlo de nuevo); 201906, con 2 rotas (`cmobile_app_trx`,
`tmobile_app`), y el test se entrenaron con esta receta. Todo lo que usa la Completa está en sus carpetas.

---

## Semillas y tiempo

| | Cuándo corre | Semillas en producción | Semillas offline |
|---|---|---|---|
| **La principal del mes** (Completa o Base) | primero, contra el reloj | todas las que entren hasta escribir la salida (mínimo previsto 3, máximo 20) | — |
| **La otra que reentrena** | después de escribir la salida | 3 | — |
| **Fallback** | primero, antes de la principal (≈ 1 min) | las 20 de 2019; no entrena | 20, con 201901–201910 |
| Base (definición) | | | búsqueda: 1 modelo por intento; corte y test: 20 |
| Completa (definición) | | | búsqueda: 1 modelo por intento; rolling: 15 por candidato y mes; test: 20 |

Antes de cada semilla de la principal se controla el tiempo: si al terminarla quedarían menos de 2 minutos del límite,
no se empieza. Ninguna estrategia que reentrena usa menos de 3 semillas, salvo que a la principal no le alcance el
tiempo (queda un aviso). En 2020, con la Completa como principal, entraron 4 semillas por mes y la salida se entregó
entre los 10,9 y los 12,2 minutos.

---

## Estrategias que no corren

Se definieron siete estrategias. Cuatro no corren, pero **no se borró nada**: su código y sus `params.json` están en
`strategies/descartadas/`, y sus resultados (rolling y predicciones) en `store/descartadas/`. No están registradas en
`strategies/__init__.py`, así que el pipeline no las carga; ninguna estrategia activa las usa. Para volver a correr
una: registrarla, agregarla a `strategies` en `config/settings.py` y correr `main.py train` (solo se ejecutan los
pasos que falten). Comparten la mecánica del rolling de la Completa (`strategies/completa/rolling.py`).

| | Qué era | Resultado | Por qué no corre |
|---|---|---|---|
| **S3** (`s3_robusta`) | la receta de la Base, con el modelo y el corte elegidos en el rolling 201906–201909 (por AUC, 20 semillas por candidato) | el rolling eligió el mismo modelo que la Base (intento 99), con corte 3,3 % en vez de 3,2 %; test 201910: 286,2 ± 4,3 M por semilla (Base: 286,5) | daba lo mismo que la Base: sirvió como verificación de que la regla de la Base elige bien. Salió el 2026-12-09 |
| **S4** (`s4_ganancia`) | S3 con las variables en pesos en nominal y percentil, búsqueda propia y modelo elegido por ganancia | intento 19, corte 3,5 %; test 201910: 292,6 ± 4,7 M por semilla | es la Completa sin el tratamiento de variables rotas: en los meses sin rotas las dos son el mismo modelo. Salió el 2026-12-09 |
| **S5** (`s5_variables`) | S4 con 17 variables nuevas: fechas relativas a la mediana del mes, sumas de canales y de tarjetas, cantidad de productos con uso, valor ÷ máximo de 6 meses | en una prueba reducida (2026-12-07, 20 semillas, 201906–201909) esas variables restaron 1,7 y 2,3 M por mes | no se entrenó: salió el 2026-12-07 por ese resultado |
| **S7** (`s7_ventana4`) | S4 reentrenada con los últimos 4 meses con clase en vez de 10 (búsqueda propia con 201905–201908) | — | no se entrenó: salió el 2026-12-09, antes del train |

Resultados reales de S3 y S4 mientras corrieron (ganancia de su lista, en millones):

| | 2019-11 | 2019-12 | 2020-01 | 2020-02 | 2020-03 | 2020-04 |
|---|---|---|---|---|---|---|
| S3 | 380,1 | 294,7 | 260,8 | 25,7 | 158,0 | 186,1 |
| S4 | 390,1 | 303,5 | 254,0 | 21,0 | 159,7 | 186,8 |
| Completa | 389,5 | 307,3 | 258,0 | 23,9 | 160,5 | 188,7 |

Las diferencias entre S4 y la Completa en los meses sin rotas vienen solo de las semillas (la Completa, como
principal, promediaba 4; S4, 3).

Una versión anterior de S5 sumaba como positivos a "las bajas de M−1" (clientes que estaban en M−1 y no en M). Se
descartó: el 99 % ya estaba en el entrenamiento como BAJA+2 de M−2, y el modelo podía aprender "la firma de ese mes"
(las filas se distinguían de las demás bajas con AUC ≈ 1,0 por fechas del calendario y deltas de variables rotas). En
una prueba controlada perdió 21 M por semilla en 201907.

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
├── features/fe_v1/, fe_v2/         variables de la Base y de la Completa
│   ├── arreglado/<yyyymm>.parquet  variables rotas arregladas
│   ├── preparado/<yyyymm>.parquet  percentil de las variables en pesos
│   └── final/<yyyymm>.parquet      lags y deltas (lo que lee LightGBM)
├── modelos/<familia>/<meses>_<hash>/semilla_<k>.txt   modelos de LightGBM (+ .json con tiempo y filas)
├── scores/<estrategia>/<yyyymm>.parquet               score y enviar de cada cliente
├── offline/<estrategia>/           búsqueda de Optuna (optuna.db) y predicciones del rolling, por semilla
├── descartadas/                    rolling y predicciones de S3 y S4 (no corren)
├── cuarentena/                     filas apartadas por número de cliente inválido o mal formadas
├── pipeline.sqlite                 ejecuciones, pasos (avance en vivo), alertas, archivos procesados, perfil de
│                                   variables, predicciones, ganancia real, curvas, importancia, tabla offline
└── logs/pipeline.log
```

- **Parquet por mes**: cada mes se escribe una vez y no se toca más. Para el mes nuevo solo se leen los dos anteriores.
- **SQLite**: viene con Python, y el dashboard la lee mientras el pipeline escribe.
- Toda escritura es atómica (archivo temporal + renombre): un corte no deja archivos a medio escribir.
- Si cambia la receta de variables, el pipeline se detiene en vez de mezclar archivos viejos y nuevos
  (`store/features/<receta>/receta.json`).

### Repositorio: qué se sube

El repositorio lleva los resultados del train de todas las estrategias: quien lo clona no reentrena (el train
completo llevó más de 50 horas).

| Se sube | Para qué |
|---|---|
| `strategies/*/params.json` | hiperparámetros, corte, candidatos, modelo elegido y test de cada estrategia |
| `store/pipeline.sqlite` | tabla `offline` (búsquedas y rolling: el train la usa para saber que ya están hechos), ejecuciones, alertas, predicciones y ganancia real que muestra el dashboard |
| `store/offline/` | Optuna de la Base y de la Completa, y las predicciones del rolling de la Completa |
| `store/descartadas/` | rolling y predicciones de las estrategias que no corren (S3 y S4), como registro |
| `store/modelos/us10_v1/201901_201910_<hash>/` | el modelo de la Fallback |
| `store/historia/`, `store/referencia/`, `store/scores/`, `store/cuarentena/`, `output/` | meses cargados y clases, referencia de calidad, predicciones y listas entregadas |

No se sube (ver `.gitignore`): `store/features/` (5,4 GB; las recalcula el primer paso del train a partir de la
historia, sin entrenar nada), los demás modelos (los mensuales se reentrenan en cada ejecución), los registros, el
crudo y los archivos de `input/`.

**Antes de subir**, sin ninguna ejecución en curso:

1. `.venv/bin/python tools/preparar_subida.py`. Vuelca el diario de `pipeline.sqlite` (lo último escrito está en
   `pipeline.sqlite-wal`, que no se sube), controla que se suba el modelo de la Fallback y que cada estrategia de
   `config/settings.py` tenga el train terminado, y lista qué se subiría y si algún archivo supera el límite de GitHub
   (aviso desde 50 MB, rechazo desde 100 MB, 2 GB por push). Con `--revisar` solo mira, sin tocar la base.
2. Prueba en un clon nuevo: copiar a una carpeta temporal solo los archivos que subiría git, correr ahí
   `main.py train` y confirmar que todo queda *Reused* salvo `variables_historia`.

**Después de clonar:** crear el entorno (Instalación) y correr `.venv/bin/python main.py train`. Recalcula las
variables y reutiliza todo lo demás: cada paso queda como *Reused*. Después se puede abrir el dashboard y procesar
meses. No hace falta `setup` ni el crudo: la historia ya está en el repositorio.

---

## Dashboard

Cada pestaña empieza con una línea que dice para qué sirve. Los resultados de los chequeos usan los términos
estándar: Passed, Warning, Critical, Blocked (el mes no se procesó), Not run. Las estrategias se muestran con sus
nombres (Base, Completa, Fallback); los nombres internos solo aparecen en la tabla de pasos de Metodología.

Se abre solo con `run` y `train` (o con `main.py dashboard`). Desde la pestaña Ejecución también se puede procesar
un mes (lanza `main.py run input/<yyyymm>.csv`). La pestaña Ejecución se actualiza cada 2 segundos y el resto cada 10,
así el resultado de un mes aparece al terminar la ejecución. Si se cambia `config/settings.py`, hay que reiniciar el
dashboard: Streamlit no vuelve a leer la configuración.

| Pestaña | Qué muestra |
|---|---|
| Ejecución | estado de cada mes (✓ procesado, ✗ falló, ⟳ procesando, ○ sin procesar, ↻ en `input/` hay una versión distinta de la procesada); selector de los meses de `input/`. Un mes con otra versión en `input/` ofrece **Reemplazar** (si no hay meses posteriores; si los hay, indica cómo deshacer). Desplegable **Volver atrás**: deshace desde el mes elegido, con confirmación. Un mes procesado muestra con qué estrategia se generó la salida, en cuántos minutos, y la tabla de chequeos (resultado, qué se encontró, qué se decidió). Un mes nuevo se puede procesar con un botón: muestra el paso en curso (y qué semilla se entrena), el reloj hasta la salida, si ya hay salida provisoria y los avisos a medida que aparecen; el botón **Detener** detiene la ejecución, con confirmación. Un mes que no se puede procesar muestra el motivo. Detalle técnico de los pasos, en un desplegable |
| Calidad de datos | variables rotas y con PSI alto mes a mes; para el mes elegido, por cada chequeo: qué pasó y cómo se abordó, con la lista de variables (rotas, con más vacíos, con cambio fuerte, si son en pesos y si están entre las 20 más importantes) |
| Estrategias | qué es cada estrategia (en viñetas, con sus semillas); el diagrama de cuándo genera la salida cada una, con los números de la regla al día; ganancia y AUC reales por mes; curva de ganancia de un mes con el porcentaje usado; coincidencia entre las listas |
| Resultados | qué se entregó cada mes (estrategia de la salida, contactados) y su ganancia real cuando se conoce (M−2), con la de las otras estrategias para comparar, la mejor del mes, los BAJA+2 y la ganancia ideal; aparte, los meses de prueba 2019 |
| Modelo | para auditar el modelo de cada estrategia: búsqueda, candidatos, rolling, hiperparámetros, curva del corte, test por semilla; semillas y meses de entrenamiento de cada mes; variables más importantes |
| Metodología | el diagrama de los pasos de cada mes y qué hace cada uno (con su nombre en el código); qué mes se usa para qué; qué hace cada estrategia y cuándo es principal; qué decide cada chequeo |

**Qué se sabe en el día** (sin clase): cuántos clientes se contactan, alertas, drift, coincidencia entre estrategias.
**Qué se sabe dos meses después** (con clase): ganancia y AUC reales, curva de ganancia; con eso se decide la
principal de los meses siguientes.

---

## Tiempos y memoria

Medido en esta máquina (Mac M3, 8 núcleos, 24 GB), con los datos reales.

**Una sola vez (offline):**

| Paso | Tiempo | Memoria máxima |
|---|---|---|
| `setup` (historia 2019: 1.563.565 filas, 154 columnas + perfil) | ≈ 30 s | 2,9 GB |
| Variables de 201901–201912 (tres capas por mes y receta) | ≈ 6 min por receta (≈ 30 s por mes) | |
| Base: Optuna, 100 intentos (201901–201908 → 201909) | 5,5 h (≈ 3,3 min por intento) | 7,3 GB residente (12,3 GB de pico total) |
| Base: corte y test, 20 semillas | ≈ 65 min | |
| Fallback: 20 semillas con 201901–201910 | ≈ 3,5 min por semilla | |
| Búsqueda de S4 (la que usa la Completa), 100 intentos | 7,9 h | |
| Rolling de S4 (6 candidatos × 4 meses × 15 semillas) | ≈ 20 h (cada mes tarda más que el anterior: 4,0, 5,0, 5,3 y 5,8 h) | |
| Completa: rolling de 201906 (90 modelos; el resto se copia de S4), corte y test | ≈ 6 h | |
| Train de S4 y la Completa (ejecución 18) | 33,8 h | |

Se puede cortar y relanzar en cualquier momento: sigue desde donde quedó. Quien clona el repositorio no lo repite.

**Cada mes (`main.py run`)**, con la Completa como principal (202001–202006, cuando corrían cinco estrategias; las
de comparación no cuentan para el límite):

| Mes | Salida entregada | Variables | Completa: semillas (tiempo) |
|---|---|---|---|
| 202001 | 11,8 min | 61 s | 4 (632 s) |
| 202002 | 12,2 min | 63 s | 4 (655 s) |
| 202003 | 11,6 min | 64 s | 4 (613 s) |
| 202004 | 10,9 min | 63 s | 4 (576 s) |
| 202005 | 11,1 min | 65 s | 4 (582 s) |
| 202006 | 11,2 min | 67 s | 4 (589 s) |

Leer el archivo, chequearlo, agregarlo a la historia, calcular clases, medir la ganancia real y elegir la principal
toma ≈ 15 s en total. Una semilla de la Completa con 10 meses (≈ 1,4 M filas) tarda ≈ 150 s; una de la Base, ≈ 100 s.
La quinta semilla no se empieza porque terminaría después del margen de 2 minutos.

Si la máquina está ocupada con otra tarea pesada, todo se alarga: en 202008 el cálculo de variables tardó 568 s en vez
de ≈ 65 s por un proceso que leía todo `store/` al mismo tiempo, la Completa no llegó a entrenar ninguna semilla y la
salida se generó con la Fallback, a los 14,1 minutos. Es el comportamiento previsto, pero conviene no correr nada
pesado durante un mes.

**En Linux (Ubuntu 24.04 en una máquina virtual de 8 núcleos y 16 GB, con las reglas anteriores):** todo va más
lento (variables 74 s, una semilla del modelo anterior de la Base 371 s, contra ≈ 240 s en la Mac), y el control de
tiempo entrenó 1 semilla en vez de 2; la salida igual se entregó a los 8,1 min, con 7,8 GB de memoria máxima. Es decir:
en una máquina más lenta el pipeline sigue entrando en los 15 minutos, promediando menos semillas.

---

## Cómo agregar una estrategia

1. Crear `strategies/<nombre>/recipe.py` con una clase que herede de `Strategy` (`strategies/core.py`) y defina
   `train_months`, `backtest_months` y `offline_steps`, además de `label` (el nombre que ve el usuario) y `bullets`
   (su descripción en viñetas para el dashboard).
2. Agregarla en `strategies/__init__.py` (REGISTRY) y en `config/settings.py` (`strategies`). Si pasa a disputar la
   salida, ajustar `champion` (la principal por defecto) o `challenger` (la que la reemplaza si le gana por más de
   `switch_margin_per_month` en los últimos `switch_months` meses medidos).
3. Correr `main.py train`: solo se ejecutan los pasos nuevos (lo demás se reutiliza). Reiniciar el dashboard.
