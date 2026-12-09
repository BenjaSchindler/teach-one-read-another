# Reproducir el resultado principal

## Qué muestra

Al modelo Qwen3.5-4B (congelado) se le entrenó un adaptador pequeño para responder "True" o "False" a
afirmaciones sobre 64 personas inventadas ("Statement: <nombre> was born in <ciudad>. True or false?").
La pérdida se calculó sobre ese único token de respuesta: el adaptador nunca fue entrenado para decir un valor.

El script `reproduce_main.py` carga el modelo base y tres adaptadores guardados (dos entrenados con los
veredictos correctos, con semillas distintas, y uno de control entrenado con los veredictos revueltos). Enciende
el adaptador **solo en los tokens del nombre de la persona**; todas las demás posiciones las calcula el modelo
base. Luego hace una pregunta abierta ("In which city was <nombre> born? ...") y mira cuál de los 32 valores
posibles queda primero. Son 192 hechos (64 personas por 3 atributos). El azar es 1 de 32, es decir 3,1 %.

El script no usa nada del código del laboratorio: solo torch, transformers y safetensors. Lee del laboratorio
únicamente datos guardados: los adaptadores, la lista de personas y hechos, y las cifras ya publicadas para
ponerlas al lado.

## Cómo correrlo

Desde la carpeta del laboratorio, un solo comando:

```
CUDA_VISIBLE_DEVICES=1 python o49/reproduce/reproduce_main.py
```

No descarga nada (lee el modelo de la caché local). Medido en nuestra corrida: cerca de un minuto (53 segundos
el script, 68 con el arranque) y 18,0 GiB de memoria de la tarjeta.

## Qué salida esperar

Una tabla de seis filas con cuatro columnas: el porcentaje que obtiene este script ("here"), el que está guardado
en `round11/premise/V-17f/results/q4/analysis.json` ("stored"), la diferencia, y en cuántos de los 192 hechos el
acierto o fallo coincide con la lectura guardada. Después, las dos ganancias del adaptador de veredictos sobre el
adaptador revuelto. La salida de nuestra corrida está en `expected_output.txt`.

Cifras guardadas:

| lectura | guardado |
|---|---|
| modelo base, sin adaptador | 2,9 % |
| adaptador de veredictos, semilla 0, solo en el nombre | 32,6 % |
| adaptador de veredictos, semilla 1, solo en el nombre | 35,4 % |
| adaptador revuelto, solo en el nombre | 6,2 % |
| adaptador de veredictos, semilla 0, en todo menos el nombre | 4,7 % |
| adaptador de veredictos, semilla 1, en todo menos el nombre | 2,1 % |
| ganancia sobre el revuelto, semilla 0 y semilla 1 | 26,3 y 29,2 puntos |

## Qué acuerdo esperar (escrito antes de correr el script)

El modelo trabaja en bfloat16 y se sabe que, cuando cambia la forma en que se agrupan los ejemplos, entre 2 y
4 % de los ejemplos cambian de acierto a fallo o al revés. Este script usa el mismo agrupamiento que la lectura
guardada (los 192 ejemplos en un solo lote, del más corto al más largo), pero el código que carga el modelo y
aplica el adaptador es nuevo. La tolerancia que fijamos antes de la corrida:

- cada uno de los seis porcentajes a no más de 3 puntos del guardado (3 puntos son 6 hechos de 192);
- cada una de las dos ganancias a no más de 4 puntos de la guardada;
- en cada fila, al menos 184 de los 192 hechos con el mismo acierto o fallo que la lectura guardada.

Si algo queda fuera de eso, el script no se ajusta: se informa y se busca la causa.

## Dónde mirar en el código

1. **La máscara del nombre**: función `name_mask` (construye la máscara: unos en los tokens del nombre), y su uso
   en `lora_hook` (la línea marcada "the mask") y en `conv_with_mask`. Esta última existe porque en 24 de las
   32 capas una de las proyecciones pasa por una convolución de 4 posiciones; ahí la máscara se aplica después
   de la convolución, para que lo que el adaptador escribe en el nombre no se filtre a las tres posiciones
   siguientes.
2. **El ranking**: función `first_of_32` (la línea marcada "the ranking"): 32 puntajes, uno por valor, leídos
   en la última posición del texto; cuenta 1 si el valor verdadero tiene el puntaje más alto.
3. **La pérdida de un solo token**: no está en este script, porque aquí no se entrena nada. Está en
   `train_one_fit.py` (la línea marcada "the loss"), que entrena un adaptador desde cero; ver la sección
   siguiente. El código de entrenamiento original del laboratorio está en `round11/premise/V-17f/v17.py`,
   funciones `train_rows` y `fit`.

## Entrenar un adaptador desde cero (opcional)

Para no tener que confiar en los adaptadores guardados, `train_one_fit.py` entrena uno nuevo con la receta del
artículo: pérdida sobre el único token "True" o "False", rango 64, 816 pasos de 32 afirmaciones, y la mitad de
cada lote con afirmaciones sobre hechos reales que el modelo base ya conoce. Sus sorteos al azar son propios, así
que el resultado es un adaptador nuevo (como una semilla más), no una copia de uno guardado.

```
CUDA_VISIBLE_DEVICES=1 python o49/reproduce/train_one_fit.py
CUDA_VISIBLE_DEVICES=1 python o49/reproduce/reproduce_main.py o49/reproduce/my_fit/verdict_fit.safetensors
```

El primero guarda el adaptador en `o49/reproduce/my_fit/verdict_fit.safetensors` (0,5 GB, no entra en git) y
al final imprime qué tan bien juzga el adaptador afirmaciones en dos redacciones que no vio. El segundo repite
la tabla y agrega dos líneas para el adaptador nuevo. Estimación antes de correrlo: unos 12 minutos y unos
20 GB de tarjeta. Medido: 760 segundos (12 minutos y 40 segundos) y 20,2 GiB. La salida del entrenamiento está en
`expected_output_train.txt` y la de la lectura del adaptador nuevo en `expected_output_my_fit.txt`.

Qué esperamos del adaptador nuevo (escrito antes de entrenarlo):

- acierto de los veredictos en redacciones no vistas: 90 % o más (los dos guardados: 98,0 y 99,0 %);
- encendido solo en el nombre, valor verdadero primero de 32: 20 % o más (los dos guardados: 32,6 y 35,4 %;
  el revuelto: 6,2 %);
- encendido en todo menos el nombre: 10 % o menos (los dos guardados: 4,7 y 2,1 %).

Si queda fuera de eso, se informa tal cual; no se cambia la receta hasta saber por qué.

Resultado de nuestra corrida (escrito después de entrenarlo; una sola corrida, sin ajustes):

| medida | adaptador nuevo | los dos guardados |
|---|---|---|
| acierto de los veredictos, redacciones no vistas | 98,2 % | 98,0 y 99,0 % |
| solo en el nombre, valor verdadero primero de 32 | 28,1 % | 32,6 y 35,4 % |
| en todo menos el nombre | 2,3 % | 4,7 y 2,1 % |
| ganancia sobre el adaptador revuelto, en el nombre | 21,9 puntos | 26,3 y 29,2 puntos |
| acierto de los veredictos en hechos reales apartados | 82,1 % | 90,5 y 85,2 % (otro sorteo de hechos) |

Las tres condiciones escritas antes se cumplen. El adaptador nuevo queda algo por debajo de los dos guardados
en el nombre (28,1 % contra 32,6 y 35,4 %): es una sola corrida con otros sorteos, y no sabemos si la diferencia
es azar entre corridas o viene de alguna diferencia pequeña entre este script y el código original.

## Qué se toma como dado

- Las personas y sus hechos se leen del archivo guardado junto a las lecturas
  (`round11/premise/V-17f/results/q4/reads/meta_w4.json`); el script no los vuelve a generar.
- Los valores posibles, las preguntas y el inicio forzado de la respuesta ("<nombre> has roots in", una redacción
  que no se usó en el entrenamiento) están escritos en el script.

---

# Reproducir el traspaso a otro modelo

## Qué muestra

El adaptador de veredictos entrenado en el modelo chico (Qwen3.5-2B) cambia el estado interno del modelo en los
tokens del nombre de cada persona. El script `reproduce_transfer.py` toma ese cambio y lo lleva al modelo mediano
(Qwen3.5-4B) **sin adaptador**, que nunca vio a esas personas. Los pasos:

1. **La diferencia de cada persona.** En el 2B se calcula el estado después de la capa 5 en los tokens del nombre,
   una vez con el adaptador encendido solo en el nombre y otra con el modelo base. La resta es un vector por cada
   token del nombre.
2. **El mapa.** Los dos modelos tienen estados de distinto tamaño (2048 y 2560 números). Se ajusta un mapa lineal
   que lleva estados del 2B a estados del 4B, usando solo textos que no tienen relación con las 64 personas:
   nombres inventados de otros mundos y preguntas de conocimiento general (3.032 textos, en `transfer_data.json`).
   Se ajustan dos mapas, cada uno con la mitad de los textos.
3. **La suma en el nombre.** La diferencia de la persona se pasa por el mapa, se multiplica por 4 y se suma al
   estado del 4B después de su capa 5, en los tokens del nombre.
4. **La lectura.** Se mira cuál de los 32 valores posibles queda primero, y se compara con tres controles: el 4B
   sin nada sumado, con un vector al azar del mismo tamaño, y con la diferencia de otra persona.

Se usan los dos adaptadores de veredictos guardados (dos semillas) y los dos mapas; la tabla promedia las cuatro
combinaciones. Se leen 138 hechos de 46 personas: las 48 que el laboratorio no usó para elegir la capa y el factor
4, menos las que no tienen otra persona comparable para el tercer control.

El script usa torch, transformers, safetensors y numpy, y toma de `reproduce_main.py` solo la lista de valores y
la redacción de las preguntas. No usa código del laboratorio.

## Cómo correrlo

Desde la carpeta del laboratorio:

```
CUDA_VISIBLE_DEVICES=0 python o49/reproduce/reproduce_transfer.py
```

No descarga nada. Carga primero el 2B y después el 4B. Estimación antes de correrlo: unos 3 minutos y unos 13 GB
de tarjeta.

## Qué salida esperar

Primero, por cada mapa, cuántos textos y filas usó y qué tan lejos queda del mapa guardado por el laboratorio.
Después una tabla de cuatro filas con el porcentaje de este script ("here"), el guardado ("stored", calculado de
`round13/premise/V-24/results/q4/score_w4.json`), la diferencia y cuántos hechos coinciden en acierto o fallo.

Cifras guardadas:

| lectura en el 4B | guardado |
|---|---|
| modelo base, sin sumar nada | 2,2 % |
| la diferencia de la propia persona, pasada por el mapa | 16,9 % |
| un vector al azar del mismo tamaño | 2,2 % |
| la diferencia de otra persona, pasada por el mapa | 1,4 % |
| ganancia sobre el control más alto | 14,8 puntos |

**Por qué estas cifras no son las de la tabla del artículo.** Para el mismo mundo el artículo da 17,6 % y este
script 16,9 %. Los dos salen del mismo archivo guardado: 17,6 % es el promedio sobre las 48 personas leídas
(144 hechos) y 16,9 % sobre las 46 que tienen otra persona comparable (138 hechos), que son las que este script
puede comparar con sus tres controles. La ganancia tampoco es la misma: los 14,8 puntos de aquí son sobre el más
alto de dos controles (vector al azar y diferencia de otra persona); los 10,9 puntos del artículo son sobre la
diferencia del adaptador revuelto pasada por el mapa, que este script no calcula porque no carga ese adaptador.

## Qué acuerdo esperar (escrito antes de correr el script)

Este script no puede dar exactamente lo guardado. El laboratorio calculó los estados de los textos del mapa junto
con miles de otros textos, en otros lotes; aquí se calculan solo los 3.032 necesarios. Con bfloat16 eso cambia un
poco los números, el mapa sale apenas distinto, y algunos hechos que estaban casi empatados pueden cambiar de
acierto a fallo o al revés. La tolerancia que fijamos antes de la corrida:

- fila del modelo base (no depende del mapa): al menos 136 de los 138 hechos iguales;
- cada mapa a una distancia menor al 5 % del tamaño del mapa guardado;
- cada uno de los tres porcentajes con vector a no más de 3 puntos del guardado;
- la ganancia a no más de 4 puntos de la guardada;
- en cada fila con vector, al menos 508 de las 552 lecturas (138 hechos por 4 combinaciones, el 92 %) iguales.

Si algo queda fuera de eso, el script no se ajusta: se informa y se busca la causa.

## Dónde mirar en el código

1. **Las diferencias por persona**: función `differences`.
2. **El mapa sobre nombres no relacionados**: función `ridge_map`; los estados de los textos los lee `states`,
   igual en los dos modelos.
3. **La suma en los tokens del nombre**: función `add_hook`, usada en `first_of_32`.
4. **Los tres controles**: en `main`, el bloque marcado "the comparisons".

## Qué se toma como dado

- Los dos adaptadores del 2B guardados en `round13/premise/V-24/results/q2/adapters/`.
- El archivo `transfer_data.json`: las 64 personas con sus hechos y los textos del mapa. Lo escribió una sola vez
  `make_transfer_data.py`, que sí usa el generador de mundos y las preguntas del laboratorio, y que comprueba que
  este script convierte esos textos en los mismos tokens que usó el laboratorio.
- La capa 5, el factor 4 y el peso de la regresión (1) son las elecciones que hizo el laboratorio con 16 personas
  apartadas; el script no las vuelve a elegir.
- Qué personas se leen y cuál es la "otra persona" de cada hecho se calculan en el script con la misma regla del
  laboratorio, y el script comprueba que coinciden con lo guardado.

## Resultado de nuestra corrida (escrito después de correrlo; una sola corrida, sin ajustes)

La salida completa está en `expected_output_transfer.txt`. Medido: 105 segundos y 18,1 GiB de tarjeta (la
estimación de 13 GB era baja: el 4B lee los 192 textos en un solo lote).

| lectura en el 4B | este script | guardado | hechos iguales |
|---|---|---|---|
| modelo base, sin sumar nada | 2,2 % | 2,2 % | 138 de 138 |
| la diferencia de la propia persona, pasada por el mapa | 16,9 % | 16,9 % | 550 de 552 |
| un vector al azar del mismo tamaño | 2,2 % | 2,2 % | 552 de 552 |
| la diferencia de otra persona, pasada por el mapa | 1,5 % | 1,4 % | 551 de 552 |
| ganancia sobre el control más alto | 14,8 puntos | 14,8 puntos | |

Los dos mapas quedan a 0,6 % del tamaño de los guardados. Las cinco condiciones escritas antes se cumplen. Por
combinación, la diferencia propia da 15,2 / 18,1 / 18,8 / 15,6 % aquí y 15,2 / 17,8 / 19,2 / 15,6 % en lo guardado.
