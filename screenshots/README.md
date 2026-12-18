# Capturas requeridas

Todas salen de **Arize Phoenix** (http://localhost:6006), salvo la 7. Los nombres de las pantallas corresponden a Phoenix v23.

**Antes de empezar:**

1. Corré la prueba de carga: `python scripts/load_test.py --auto-approve`. Al terminar, imprime el **rango horario** de la corrida.
2. Entrá a Phoenix → **Projects → `orquestador-api`**. Arriba aparecen las pestañas *Spans · Traces · Sessions · Metrics*.
3. Arriba a la derecha está el selector de tiempo, que por defecto dice "Last 7 Days". Elegí un rango personalizado que cubra la corrida, para no mezclar trazas de pruebas anteriores.

| # | Archivo | Qué tiene que verse | Cómo tomarla |
|---|---|---|---|
| 1 | `01_lista_trazas.png` | La lista de trazas de la corrida, con las columnas *latency*, *total tokens* y *total cost*. | Pestaña **Traces**. Que se vean las filas de los jobs; las de minutos de latencia son los `job.run`. Con el botón **Columns** podés activar *name* para que se lea `job.run`. |
| 2 | `02_arbol_traza.png` | El árbol de spans de **un** job, de la raíz a las llamadas al LLM. | En **Traces**, hacé clic en la fila con más tokens (la consulta 4). Se abre el detalle: a la izquierda, el árbol `job.run` → `orquestador` → `supervisor` / `investigador` / `analista` … → herramientas (`buscar_clausulas`, `proyectar_costo`) → `ChatAnthropic`. Expandí algunos nodos y seleccioná un `ChatAnthropic`, así el panel derecho muestra el modelo y los tokens. |
| 3 | `03_hitl_pausa_reanudacion.png` | Un job que pausó y se reanudó: varias trazas con el mismo `session.id`, más los eventos de pausa y reanudación. | Pestaña **Sessions** → la sesión cuyo ID es el `job_id` de la consulta 4 o la 5 (está en `results/load_test_*.json`). Se ven sus trazas en orden: la de antes de la pausa y la de después. Si hay lugar, abrí el span `job.run` de la segunda y mostrá la sección *Events* (`hitl.reanudacion`). |
| 4 | `04_costo_por_ejecucion.png` | El costo de cada ejecución. | Pestaña **Traces**, con la columna **total cost** visible (la misma vista de la captura 1 sirve, pero enfocada en el costo). También vale la pestaña **Sessions**, que suma el costo de cada job completo (pausa + reanudación). |
| 5 | `05_latencia_p95.png` | La latencia **p95**. | En la parte de arriba de la pestaña **Traces** está el gráfico **Trace latency**, que muestra las líneas P50, P75, P90, **P95** y P99. Pasá el mouse sobre el punto de la corrida para que aparezca el tooltip con los valores. Otra opción es la pestaña **Metrics**. |
| 6 | `06_job_failed.png` | Un job FAILED con su span `job.run` en **ERROR** (rojo) y la excepción. | Ver el paso a paso en el README principal. Después, en **Traces**, escribí `status_code == 'ERROR'` en el filtro, abrí la traza y seleccioná `job.run`. En *Events* aparece la excepción (`TimeoutError`). |
| 7 | `07_swagger.png` *(opcional)* | La documentación OpenAPI con los 5 endpoints. | http://localhost:8000/docs |

**Cómo guardarlas:** con `Win + Shift + S`, guardá cada una en esta carpeta (`screenshots/`) con el nombre exacto de la tabla.
