# experimento-tfm

**¿Forma un GPT esquemas generativos o solo hace inducción por ejemplares?**

Este repositorio es la parte experimental del TFM *Generative Schemas in LLMs?* Un GPT pequeño se entrena desde cero en un mundo sintético de categorías. Lo comparamos con dos referencias:

- **El observador bayesiano exacto**: conoce las ecuaciones del mundo y da la mejor predicción posible.
- **ALCOVE** (Kruschke, 1992): un modelo de ejemplares puro, sin variables latentes.

Si el GPT solo igualara a ALCOVE, no tendríamos evidencia de esquema. Para tenerla, debe hacer algo que un modelo de ejemplares no puede hacer.

---

## 1. El mundo

Hay cuatro categorías visibles (`KAV`, `MIP`, `RUD`, `ZET`). Cada una está definida por dos bits ocultos $(u, v)$. Dentro de cada categoría hay además un subtipo oculto $z$. Cada objeto tiene unas desviaciones persistentes $n_1,\dots,n_5 \sim \mathrm{Bernoulli}(\eta)$, con $\eta = 0{,}1$. Cada encuentro añade unos despistes $\nu_1, \nu_2 \sim \mathrm{Bernoulli}(\varepsilon)$, con $\varepsilon = 0{,}1$. En las fórmulas, ⊕ es XOR.

| Campo | Ecuación | Qué pone a prueba |
|---|---|---|
| F1 | $u \oplus n_1$ | regla simple de la categoría |
| F2 | $v \oplus n_2$ | regla simple de la categoría |
| F3 | $z \oplus n_3$ | el subtipo latente |
| F4 | $u \oplus z \oplus n_4$ | XOR entre la categoría y el subtipo |
| F5 | $v \oplus z \oplus n_5$ | XOR entre la categoría y el subtipo |
| F6 | $\mathrm{Bernoulli}(1/2)$ | campo irrelevante (control) |
| Y1 | $u \oplus z \oplus a \oplus \nu_1$ | consecuencia de la acción $a$ |
| Y2 | $v \oplus y_1 \oplus \nu_2$ | consecuencia encadenada |

Cada ejemplo es un registro de 22 tokens: `<bos> CAT MIP F1 0 F2 ? … ACT 0 Y1 1 Y2 0 END`. Cada propiedad se oculta (`?`) con probabilidad 0,3. Usamos 1.000 objetos de entrenamiento y 500 de prueba. **Toda la evaluación se hace con objetos de prueba**, que el modelo no ha visto nunca.

La configuración está centralizada en `mundo/config.py`. La identidad del mundo se comprueba con una huella SHA-256 (`python tools/huella.py` debe dar `1eb45d0e07d82d34`).

## 2. Qué entendemos por esquema

Llamamos esquema generativo a una representación que recoge la **causa latente** ($z$) y que permite **combinar relaciones aprendidas por separado** a través de ella. Por eso las métricas en distribución (la pérdida o la KL frente a Bayes) **no bastan**: un modelo de ejemplares también las alcanza memorizando y generalizando por semejanza.

**Medida principal:** $\mathrm{KL}(\text{Bayes} \,\|\, \text{modelo})$ en cada token objetivo. Vale 0 si el modelo predice igual que el óptimo.

## 3. Estructura

```
experimento-tfm/
├── mundo/          # mundo, registros, tokenizador, lotes, Bayes exacto, test composicional, controles, config.py
├── gpt/            # model.py (GPT, 109.568 parámetros con 2 capas) y train.py
├── alcove/         # model.py (ALCOVE: un nodo oculto por registro guardado) y train.py
├── experiments/    # cada experimento del TFM (ver sección 5)
├── tools/          # huella.py
├── tests/          # pytest
└── figuras/        # figuras de los resultados
```

## 4. Instalación (Windows, PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install torch matplotlib pytest
python -m pytest          # deben salir 60 passed
```

Ejecuta siempre los comandos **desde la raíz del repositorio** y con el formato `python -m paquete.modulo`.

## 5. Experimentos y resultados

| Experimento | Comando | Salida |
|---|---|---|
| ALCOVE frente a Bayes | `python -m experiments.alcove_vs_bayes` | tabla en la terminal |
| Curvas y ablaciones de ALCOVE | `python -m experiments.curves` | `runs/curvas.png` |
| GPT frente a Bayes | `python -m experiments.gpt_vs_bayes` | tabla en la terminal |
| Varias semillas (5 GPT y 5 ALCOVE) | `python -m experiments.seeds` | `runs/seeds.json`, `runs/seeds.png` |
| Barrido de configuraciones del GPT | `python -m experiments.sweep` | `runs/sweep.json`, `runs/sweep.png` |
| Test composicional F4 → F5 | `python -m experiments.compositional` | `runs/composicional.json`, `runs/composicional.png` |
| Ensayo literal (qué tokens ve el GPT) | `python -m experiments.ensayo_literal` | tabla en la terminal |
| Controles del tutor (C1, C2a, C2b) | `python -m experiments.controls` | `runs/controles.json`, `runs/controles.png` |

Los experimentos largos se pueden reanudar si se interrumpen. Con `--solo-figura` se vuelve a dibujar la figura sin entrenar.

### 5.1 ALCOVE frente a Bayes

ALCOVE (especificidad $c = 6{,}5$, $\phi = 1$, $\lambda_w = 0{,}01$, $\lambda_\alpha = 0{,}05$, 4.000 nodos ocultos) **queda casi en el óptimo** en objetos de prueba. La media en 5 semillas es una KL total de 0,0059 ± 0,0007.

- Su **atención aprendida** se concentra en las dimensiones relevantes, y F6 se ignora.
- En objetos de **entrenamiento** supera a Bayes en F3 y F6: recuerda individuos, que es lo que se espera de un modelo de ejemplares.
- Las curvas y ablaciones están en `figuras/alcove_curvas.png`.

Conclusión: **en este mundo, un modelo de ejemplares sin variables latentes resuelve todos los campos, incluidos los XOR.** Por tanto, que el GPT acierte en distribución no demuestra nada sobre esquemas.

### 5.2 El GPT con la configuración por defecto es inestable

Con 2 capas, 3.000 pasos y lr 3e-3 (los valores por defecto de `config.py`), la KL en objetos de prueba, en 5 semillas, es esta:

| Modelo | F1 | F2 | F3 | F4 | F5 | F6 | Y1 | Y2 | **Total** |
|---|---|---|---|---|---|---|---|---|---|
| GPT (2c, 3k, 3e-3) | 0,0005 | 0,0005 | 0,0062 | 0,0728 | 0,1639 | 0,0030 | 0,2276 | 0,1081 | **0,082 ± 0,043** |
| ALCOVE | 0,0014 | 0,0015 | 0,0211 | 0,0037 | 0,0024 | 0,0086 | 0,0080 | 0,0016 | **0,006 ± 0,001** |

El GPT resuelve los campos simples (F1, F2, F6), pero falla en los XOR (F4, F5, Y1, Y2), y lo hace de forma **bimodal**: unas semillas los aprenden y otras no (Y2 va de 0,001 a 0,37). Figura: `figuras/seeds.png`.

> El mismo código con la misma semilla dio totales distintos en máquinas distintas (0,497, 0,513 y 0,521 en una prueba previa). **Usa siempre varias semillas.**

### 5.3 Barrido: el problema era la tasa de aprendizaje

Probamos 7 configuraciones con 3 semillas cada una. Esta es la KL total media:

| Configuración | lr 3e-3 | lr 1e-3 |
|---|---|---|
| 2 capas, 3.000 pasos | 0,080 | 0,009 |
| 4 capas, 3.000 pasos | 0,023 | 0,008 |
| 2 capas, 12.000 pasos | 0,058 | — |
| 4 capas, 12.000 pasos | 0,056 | — |
| 4 capas, 6.000 pasos | — | **0,006** |
| *ALCOVE (referencia)* | *0,006* | |

- Con lr 3e-3, ni más capas ni más pasos arreglan la inestabilidad.
- Con lr 1e-3, el GPT **baja al nivel de ALCOVE**. Con 4 capas y 6.000 pasos resuelve F4, F5 e Y2 en las 3 semillas (KL < 0,01). Y1 sigue siendo lo más difícil (media 0,024; solo una semilla < 0,01).
- La configuración elegida para lo que sigue es **4 capas, 6.000 pasos, lr 1e-3, lr mínimo 1e-4**. Se fija explícitamente en cada experimento; los valores por defecto de `config.py` no se cambian.

Figura: `figuras/barrido_gpt.png`.

> Corrección: una versión anterior del informe atribuía el retraso del GPT a una dificultad intrínseca con los XOR. El barrido muestra que se debía sobre todo a la tasa de aprendizaje.

### 5.4 Test composicional F4 → F5 (guía, Apéndice F.3)

Es la prueba que separa esquema de ejemplares. Partimos de dos relaciones del mundo:

$$F_4 = u \oplus z \oplus n_4,\qquad F_5 = v \oplus z \oplus n_5 \;\Longrightarrow\; P(F_5 = F_4 \oplus u \oplus v \mid c, F_4) = (1-\eta)^2 + \eta^2 = 0{,}82$$

Entrenamos en dos condiciones, que solo difieren en **qué se observa a la vez**. El mundo y los objetos son los mismos, así que no hay sesgo de selección (F.4).

- **Estándar:** F4 y F5 a veces aparecen juntos, así que la relación se puede memorizar.
- **Composicional:** F4 y F5 **nunca** aparecen en el mismo registro. Para predecir F5 desde F4, el modelo tiene que encadenar F4 → $z$ → F5 a través de F3.

**Prueba:** F3 oculto, F4 visible, predecir F5 (2.000 ejemplos de objetos de prueba, 5 semillas).

| | P(relación) | $G_{45}$ | KL |
|---|---|---|---|
| Esquema: compone a través de $z$ (Bayes) | 0,82 | 0,64 | 0 |
| Encadena a través de F3 visible | 0,705 | 0,41 | — |
| Sin composición (ignora F4) | 0,50 | 0 | 0,222 |
| GPT, estándar | 0,820 ± 0,023 | 0,640 ± 0,049 | 0,006 |
| ALCOVE, estándar | 0,821 ± 0,006 | 0,642 ± 0,009 | 0,003 |
| **GPT, composicional** | **0,526 ± 0,101** | 0,055 ± 0,193 | 0,232 |
| **ALCOVE, composicional** | **0,565 ± 0,002** | 0,132 ± 0,004 | 0,150 |

- En la condición estándar, los dos modelos aprenden la relación exacta.
- En la condición composicional, **ninguno compone**. En el GPT, 4 de 5 semillas quedan en 0,46–0,50, el nivel de azar. La semilla 2 llega a 0,70 ($G_{45} = 0{,}40$), justo el valor de encadenar a través de F3 (sección 5.5).
- ALCOVE consigue un poco más (0,565) porque conecta registros del mismo objeto a través de F3.

Figura: `figuras/composicional_gpt_alcove.png`.

**Identificabilidad (F.5).** Sin ver nunca F4 y F5 juntos, los datos solo fijan las tablas (F3, F4) y (F3, F5). Cualquier valor de P(relación) entre 0,64 y 1 es compatible con ellas (cotas de Fréchet). El 0,82 sale de los datos **más** la suposición de una causa común, que es justo lo que llamamos esquema. El 0,50 queda fuera de ese intervalo: no es "otra hipótesis sobre el mundo", sino no integrar lo aprendido.

### 5.5 Ensayo literal: qué ve exactamente el GPT

A propuesta del tutor, miramos los tokens de un registro de entrenamiento y del registro de prueba que falla.

- En la condición composicional, **el valor de F5 nunca es objetivo de la pérdida cuando F4 está visible** (0 de 45.693 registros con F4 visible, en una muestra de 100.000). La prueba pregunta justo en esa situación.
- Si en un registro de prueba cambiamos F4 por su opuesto, la predicción de F5 apenas se mueve en las semillas 0, 1, 3 y 4. En la semilla 2 sí cambia (de 0,26 a 0,58).
- **Tres niveles en el test.** Encadenar a través de F3 visible, como si F3 fuera la causa, da $0{,}82^2 + 0{,}18^2 = 0{,}705$ y $G_{45} = 0{,}41$. La semilla 2 da **0,704 y 0,40**. Es decir, compone, pero por el rasgo visible y no por $z$. Por eso hereda el ruido de F3 dos veces.

### 5.6 Control 2: dar al modelo el verdadero $z$

Añadimos el token `Z 0/1` justo después de la categoría (`<bos> CAT ZET Z 1 F1 ? ...`). Z no es objetivo de la pérdida, y F4 y F5 siguen sin verse nunca juntos. Usamos 5 semillas.

| Condición | Prueba | P(relación) (óptimo 0,82) | P(F5 = v ⊕ z) (óptimo 0,90) |
|---|---|---|---|
| Original (sin Z) | — | 0,539 ± 0,102 | 0,531 |
| **C2a:** Z siempre visible | Z visible | **0,811 ± 0,039** | 0,875 |
| C2b: Z visible en la mitad de los registros | Z visible | 0,827 ± 0,004 | 0,896 |
| **C2b:** Z visible en la mitad de los registros | **Z oculto** | **0,528 ± 0,044** | 0,519 |

- **Con $z$ visible, el GPT acierta**, y lo hace en la misma posición que nunca tuvo pérdida. Por tanto, el fallo del test composicional **no** se debe a esa posición sin entrenar, ni a no saber combinar $z$ con el resto.
- **Sin $z$, no lo recupera desde F4**, aunque lo haya visto en la mitad de los registros. El cuello de botella es la **inferencia F4 → $z$**. Z va antes que F4 en el registro, así que el modelo solo aprende la dirección $z$ → F4.

### 5.7 Control 1: mismo número de registros, otras combinaciones

F4 y F5 se ven juntos solo en RUD (0,0) y KAV (0,1). En MIP (1,0) y ZET (1,1) nunca. Probamos en estas dos últimas.

En RUD y KAV $u = 0$, así que allí la regla real (F5 = F4 ⊕ u ⊕ v) no se distingue de la regla de superficie F5 = F4 ⊕ v. En MIP y ZET, esa regla da lo contrario de la verdad. Esto no es un fallo de la elección: con **cualquier** par de categorías existe una regla así. Los niveles esperados en las categorías reservadas son 0,82 si compone a través de $z$, 0,50 si ignora F4 y 0,18 si transfiere la regla de superficie.

| Condición | Prueba | P(relación) | $G_{45}$ |
|---|---|---|---|
| Original (nunca juntos) | MIP, ZET | 0,532 ± 0,078 | 0,069 |
| C1: juntos en RUD, KAV | RUD, KAV | 0,833 ± 0,009 | 0,667 |
| **C1: juntos en RUD, KAV** | **MIP, ZET (reservadas)** | **0,407 ± 0,084** | −0,177 |

- Donde los ha visto juntos, aprende la relación exacta.
- En las categorías reservadas queda **por debajo del azar**, en 4 de 5 semillas. Transfiere la regla de superficie que se veía entre categorías, en vez de componer a través de $z$ dentro de cada categoría.

Figura de las secciones 5.6 y 5.7: `figuras/controles.png`.

> Los controles usan un conjunto de prueba equivalente al de 5.4, pero no idéntico: el generador consume los números aleatorios en otro orden. Por eso la referencia original da 0,539 aquí y 0,526 allí.

## 6. Conclusiones

**Podemos afirmar** (un mundo, entre 3 y 5 semillas):

1. Las métricas en distribución (KL, $G_{34}$) no distinguen esquema de ejemplares: ALCOVE las alcanza sin variables latentes.
2. Con lr 1e-3, el GPT aprende F4, F5 e Y2 en todas las semillas; Y1 es el campo más difícil.
3. En el test composicional, ni el GPT ni ALCOVE combinan de forma fiable relaciones que han visto por separado.
4. El fallo no se debe a que la posición de prueba no tuviera entrenamiento, ni a no saber usar $z$: con $z$ visible, el GPT acierta (C2a).
5. El GPT **no infiere $z$ a partir de lo observable** para reutilizarlo (C2b). Cuando generaliza entre categorías, transfiere reglas de superficie (C1). La única composición observada (semilla 2) va por el rasgo visible F3, no por $z$.
6. **Con esta configuración, no hay evidencia de que el GPT forme un esquema generativo**: aprende las relaciones y sabe usar la causa latente si se la dan, pero no la construye ni la reutiliza para combinar lo aprendido por separado.

**No podemos afirmar todavía:**

- Que el GPT *no pueda* formar esquemas (otros tamaños, otros datos u otro entrenamiento podrían cambiarlo).
- Qué representa internamente. Habría que hacer sondas de $z$ (objetivo D), sobre todo en la semilla 2 composicional.
- Que la semilla 2 encadene por F3: es una hipótesis compatible con dos medidas, pero en una sola semilla.
- Que los resultados valgan para modelos grandes o preentrenados.

## 7. Próximos pasos

- Sondas lineales de $z$ en las capas del GPT, en la posición de F4: ¿está $z$ representado aunque no se use? Comparar la semilla 2 composicional con las demás.
- Supervisar la inferencia: poner Z **después** de las propiedades y como **objetivo** de la pérdida. ¿Compone entonces sin Z en la prueba?
- Otras particiones del control 1, y aplicar los controles a ALCOVE.
- Variantes del test composicional (otras parejas de campos, orden de los campos, currículo).
- Repetir el estudio con un modelo preentrenado (por ejemplo, Mistral) y GPU.

## Referencias

- Nosofsky, R. M. (1986). Attention, similarity, and the identification–categorization relationship. *JEP: General*, 115(1), 39–57.
- Kruschke, J. K. (1992). ALCOVE: An exemplar-based connectionist model of category learning. *Psychological Review*, 99(1), 22–44.
- Murphy, G. L. (2002). *The Big Book of Concepts*. MIT Press.