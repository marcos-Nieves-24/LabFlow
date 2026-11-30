# Learning in Public — borradores (NO PUBLICAR sin aprobación explícita)

Texto en un registro más cercano a cómo escribís vos: directo, sin frase de informe,
sin "protocol comparison" ni"performance claim". Decí lo que pasó y listo.

---

## X — versión corta (para el tuit con `assets/hw8_summary.png`)

> Terminé el HW8 de #mlzoomcamp. Entrené una red chokeana para distinguir abejas
> por el zumbido, con todo fijado: seed 42, CPU, 10 épocas normales y 10 con
> augmentation.
>
> Lo que más me gustó: el modelo sale con un solo logit y `BCEWithLogitsLoss`
> hace el sigmoid por adentro. La primera parte sobreajustó feo (0.94 en train,
> 0.65 en eval). Con augmentation las curvas se pegaron. El eval nunca se tocó,
> así que no es una comparación de resultados, es ver cómo se porta el modelo.
>
> Código y los JSON con las métricas:
> https://github.com/marcos-Nieves-24/machine-learning-zoomcamp/tree/feat/hw8-deep-learning/homework-8
>
> #mlzoomcamp @AlexeyGrigorev @DataTalksClub

*(Nota: el texto de arriba es más largo que el límite de 280 de X. Si lo aprobás,
lo ajusto yo a 280 sin quitarle el tono, recortando el link, que X lo acorta solo.)*

---

## X — versión alternativa, aún más corta

> HW8 de #mlzoomcamp hecho. Red chica en PyTorch para clasificar zumbidos,
> corrida en CPU con todo fijado: seed 42, 10 épocas normales y 10 con
> augmentation.
>
> Me re copó que el modelo devuelve un logit nomas y la pérdida le hace el
> sigmoid adentro. Mirá las curvas: al principio sobreajusta, con augmentation
> se acomoda. Ese era el punto del ejercicio.
>
> Código + métricas:
> https://github.com/marcos-Nieves-24/machine-learning-zoomcamp/tree/feat/hw8-deep-learning/homework-8
> #mlzoomcamp @AlexeyGrigorev @DataTalksClub

---

## DEV — artículo (con `assets/training_curves.png` de portada)

Título: `HW8 de #mlzoomcamp: cuando tu modelo sobreajusta y la augmentation lo,acomoda`

Tags: `mlzoomcamp`, `machinelearning`, `pytorch`, `python`

```markdown
Hice el módulo 8 de ML Zoomcamp y me pasó algo que valía la pena contar.
Agarré un clasificador binario en PyTorch para distinguir zumbidos de abejas
(curly vs straight) y lo corrí con el setup que fija el homework: dataset,
split, arquitectura, semilla y transformaciones. Nada de inventar.

![Curvas de loss y accuracy](https://raw.githubusercontent.com/marcos-Nieves-24/machine-learning-zoomcamp/feat/hw8-deep-learning/homework-8/assets/training_curves.png)

Primero entrené 10 épocas normales. El modelo aprendió rápido: train accuracy
subió a 0.94. Pero en las 201 imágenes que nunca vio se quedó en ~0.65. O sea,
memorizó el train. Y la loss de evaluación, en vez de bajar, subió. Clásico
sobreajuste, y se ve en la gráfica.

Después, sin tocar el modelo ni el optimizador, cambié solo el transform de
train: rotaciones, recortes y flip horizontal. La evaluación quedó congelada.
Train accuracy bajó a ~0.72 -no porque el modelo empeorara, sino porque las
imágenes ahora venían rotadas y recortadas- y las dos curvas se acercaron.

Lo que me quedó:
- El modelo devuelve un logit, no una probabilidad. `BCEWithLogitsLoss` junta
  sigmoid y cross-entropy en una operación estable. Si le ponés sigmoid adentro
  también, lo rompés sin darte cuenta.
- "Poner seed 42" no alcanza. El loader shuffled necesita su propio generador,
  `num_workers=0` y los threads fijos, sino las imágenes aumentadas cambian de
  orden y los números se mueven.
- No compararía 0.81 de train contra 0.72 de eval como si fuera antes/después.
  Son conjuntos distintos. Lo que muestra la gráfica es el comportamiento, no
  una mejora de accuracy.

Todo el código, los dos JSON con las 20 épocas y el script que genera las
gráficas están acá:
https://github.com/marcos-Nieves-24/machine-learning-zoomcamp/tree/feat/hw8-deep-learning/homework-8

#mlzoomcamp @AlexeyGrigorev @DataTalksClub
```
