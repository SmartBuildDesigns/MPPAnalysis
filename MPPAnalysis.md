# 1.Introducción 
El siguiente análisis es del artículo en donde [ge, Collins] desarrollan una propuesta para etiquetar y contar de manera efectiva y robusta personas en cualquier tipo de escenario, enfrentándose a diversos retos que conlleva desarrollar aplicaciones en tiempo real. Un excelente ejemplo de modelado estadístico bayesiano en visión por computadora. El impacto que tuvo en su momento se debe a su metodología novedosa, además de que no es un modelo de caja negra si no con varios componentes de aprendizaje e inferencia.

# 2. El desafío: Contar en Oclusión
El problema principal que busca dar solución el modelo propuesto por el artículo es contar personas cuando se superponen a lo que se le conoce como oclusión. Podemos entenderlo matemáticamente de la siguiente manera: 

Función de Visibilidad $\(V(x,\omega )\)$: Es una función binaria (booleana) que toma un punto $\(x\)$ en una superficie y una dirección $\(\omega \)$, y devuelve:
* $\(V(x,\omega )=1\)$ si el punto $\(x\)$ es visible desde la dirección $\(\omega \)$.
* $\(V(x,\omega )=0\)$ si el punto $\(x\)$ está ocluido en esa dirección. 

Por lo que un método simple de conteo de blobs no sería suficiente para enfrentarse al reto.

# 3. Desarrollo
El desarrollo se divide en dos fases principales
1. **Fase de Aprendizaje(Offline)**: Aprender cómo se ven las personas en una escena en específico.
2. **Fase de inferencia(Online)**: Usar ese aprendizaje para encontrar y contar las personas en un nuevo fotograma.

## 3.1 Marked Point Processes for Crowd Counting

Consideraremos el problema de contar peatones en un video frames dado una mascara de substracción de fondo, por lo que nuestra primer tarea y pre-requisito para comenzar con el modelo propuesto por [ge, Collins] es obtener una mascara de primer plano. 

### Pre-requisito
1. Implementa un algoritmo robusto de sustracción de fondo (p.ej., MOG2 de OpenCV).

```PSEUDOCÓDIGO
FUNCIÓN MOG2_SubstracciónFondo(flujo_video):
    // Inicializar el modelo de fondo (GMM) para cada píxel
    Crear backSubstractorMOG2 con parámetros (historia, num_gaussianas, umbral_sombra)

    PARA CADA fotograma EN flujo_video:
        // Aplicar el modelo al fotograma actual
        mascara_primer_plano = backSubstractorMOG2.aplicar(fotograma)

        // Opcional: Aplicar operaciones morfológicas (apertura, cierre) para reducir ruido
        mascara_primer_plano = OperacionesMorfologicas(mascara_primer_plano)

        // Devolver la máscara binaria que distingue el primer plano del fondo
        MOSTRAR mascara_primer_plano

    FIN PARA
```
### **Fase de Aprendizaje(Offline)**
En el prototipo se realiza un proceso de marcas condicional (MPP). La marca es la forma de la persona (tamaño, orientación y apariencia). Es condicional porque la forma de la persona depende de dónde está en la imagen (la perspectiva hace que las personas lejanas sean más pequeñas). Entonces por este motivo y como se mencionó anteriormente el "Aprender cómo se ven las personas" depende de parámetros **geométricos(extrinsecos)** y parámetros de **apariencia(intrinsecos)** asi lo mencionan en su proceso de marcas condicional.

**1. Mapeo de Forma Extrínseca (La Geometría)**
Esto define la geometría de la escena (escala y orientación).

*La Tarea (Tamaño): Estimar el punto de fuga vertical de la escena.*
* Cómo se hace: Ejecutar una segmentación de fondo en un video de entrenamiento corto.
* Calcular los ejes principales de todos los "blobs" (personas) para eso usamos $findContours$ de OpenCV posteriormente usamos $fitEllipse$ para obtener los datos del centro de una elipse $(x,y)$ los datos de $(w,h)$ $w = ancho$, $h = alto$ y $\theta$ que es el ángulo. Dando forma asi al prior del *conditional mark process*:
  
$\pi(s_i)= \pi(p_i)\pi(w_i, h_i, \theta_i | p_i)$

* Usar RANSAC para encontrar el punto de intersección donde la mayoría de los ejes convergen (ese es el punto de fuga).
* Usan regresión (mínimos cuadrados re-ponderados) para aprender una función lineal que mapea la fila (coordenada Y) de la imagen con la altura y anchura del "blob" de una persona.
* Resultado: Una tabla (lookup table) que te dice la orientación "vertical" correcta para cualquier píxel de la imagen.

Ejemplo:
| **Modelo de Tamaño (RANSAC)** | **Valor / Fórmula** |
|-------------------------------|---------------------|
| Desv. Estándar (Ancho)        | 10.29 píxeles       |
| Desv. Estándar (Alto)         | 104.64 píxeles      |
| Fórmula de Ancho              | Ancho ≈ 0.04 * (Posición Y) + 16.17 |
| Fórmula de Alto               | Alto ≈ 0.18 * (Posición Y) + 38.40  |



Tu Tarea (Orientación): Estimar la orientación de una persona en función de su ubicación.
* Estima la media de los angulos
* Estima la desviación estandar de los angulos
* Con eso podemos estimar su orientación.
* Resultado: Una tabla (lookup table) que te da el alto y ancho promedio (y la varianza) para cualquier píxel.

| **Modelo de Orientación (Simplificado)** | **Valor** |
|------------------------------------------|------------|
| Ángulo Medio                             | 74.66 grados |
| Desv. Estándar                           | 79.97 grados |

**2. Clases de Forma Intrínseca (La Apariencia)**

Esto define la "apariencia" o silueta de una persona, independientemente de la perspectiva.El artículo no usa simples rectángulos; aprende las formas reales.

* La Tarea (El Modelo): Aprender un conjunto de "prototipos de forma".
* ¿Cómo se hace?: Usando un modelo llamado Mezcla de Distribuciones de Bernoulli (Mixture of Bernoulli distributions).
* En español simple: En lugar de una forma binaria (0 o 1), cada prototipo es una imagen en escala de grises donde cada píxel tiene un valor entre 0 y 1, que representa la probabilidad de que ese píxel sea "primer plano" (foreground).
* La Tarea (El Aprendizaje): Entrenar este modelo de mezcla. ¿Cómo se hace?: Extraer muchas máscaras de primer plano de personas individuales (usando bounding boxes de verdad de campo o "ground truth") de un video de entrenamiento. Usar el algoritmo EM (Expectation-Maximization) para agrupar estas formas en $K$ prototipos distintos.
* Refinamiento: Usar una versión "ponderada" (para dar más importancia a los bordes) y un "Dirichlet prior" (para determinar automáticamente el número $K$ de formas).



