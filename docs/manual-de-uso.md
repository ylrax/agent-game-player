# Manual de uso — Agente autónomo de juegos

Guía práctica para poner en marcha y operar el agente. Para el **diseño** ver
[arquitectura-agente-juegos.md](arquitectura-agente-juegos.md); para el **plan de
implementación** ver [plan.md](plan.md); para las **reglas del proyecto**, [../CLAUDE.md](../CLAUDE.md).

El sistema captura una región fija de tu pantalla, se la pasa a un LLM multimodal y
ejecuta clics/teclas reales sobre el juego. Dos piezas:

- **API (FastAPI)** — aloja el bucle del agente en hilos de fondo. Es donde vive toda la
  lógica (captura, LLM, ejecución de acciones, traza).
- **UI (Streamlit)** — cliente fino: edita la configuración, controla la sesión y pinta
  estado + traza. **No** contiene lógica del agente; solo llama a la API.

---

## 1. Requisitos previos

- **Windows** (el ejecutor mueve el ratón/teclado reales y la captura es de esa pantalla).
- **Python 3.11** del sistema y **[uv](https://docs.astral.sh/uv/)** como gestor.
  > El proyecto fuerza el Python del sistema (`tool.uv.python-preference = "only-system"`):
  > los builds de uv para 3.13/3.14 traen una OpenSSL que aborta el TLS en Windows.
- Un **proveedor de LLM con visión**, una de estas dos opciones:
  - **LM Studio** (local) sirviendo un modelo multimodal (p. ej. `gemma-3-12b`) en
    `http://localhost:1234/v1`. Sin coste, sin red externa.
  - **Gemini** (nube). Requiere `GEMINI_API_KEY`.
- El **juego abierto en el navegador**, visible y en una posición estable de la pantalla.

### Instalación

```powershell
uv sync                  # crea .venv e instala todo desde uv.lock
uv run pytest -q         # 100 tests en verde = entorno OK
```

> Si algún comando `uv` que sale a la red falla por el CA del proxy corporativo, añade
> `--native-tls` (o exporta `UV_NATIVE_TLS=1`).

---

## 2. Configurar el juego (`configs/*.yaml`)

Cada partida se describe con una plantilla YAML (esquema completo en §9 del diseño). La
del juego de prueba es [../configs/2048.yaml](../configs/2048.yaml). Bloques:

```yaml
game:           # se inyecta en el system prompt del LLM
  name: "2048"
  description: "..."
  objective: "..."
  mechanics: [ "...", "..." ]
  rules: [ "..." ]
  win_condition:  "..."
  lose_condition: "..."

capture:
  region: { left: 700, top: 300, width: 500, height: 500 }  # PÍXELES de pantalla
  grid:   { cols: 8, rows: 8 }     # rejilla de ayuda visual (grounding)
  interval_s: 1.5                  # pausa entre ciclos

llm:
  provider: lmstudio               # lmstudio | gemini
  model: "gemma-4-12b"
  base_url: "http://localhost:1234/v1"   # solo lmstudio
  temperature: 0.2

run:
  mode: auto                       # auto | step
  max_steps: 300                   # corta el bucle
  stuck_threshold: 4               # ciclos sin cambio antes de disparar recover
```

La configuración se valida en el servidor (Pydantic, validación estricta): una clave
desconocida, un bloque que falte o un tipo incorrecto se rechaza con error 422.

### 2.1 Calibrar `capture.region` (el paso que más falla)

`region` son **píxeles absolutos** del recorte que se captura: `left`/`top` es la esquina
superior izquierda; `width`/`height`, el tamaño. Debe encuadrar **solo el tablero del
juego**, sin barras del navegador ni márgenes.

Para medirlos, una captura de pantalla y un editor de imágenes (Paint sirve): sitúa el
cursor en la esquina superior izquierda del tablero para leer `left`/`top`, y en la
inferior derecha para deducir `width = x2 - left`, `height = y2 - top`.

> Mantén la ventana del navegador **quieta** durante la sesión: el mapeo de coordenadas
> asume que la región no se mueve.

### 2.2 Elegir proveedor

- **LM Studio:** arranca LM Studio, carga un modelo de visión y activa el servidor local
  (OpenAI-compatible). Pon `provider: lmstudio` y el `base_url`/`model` correctos.
- **Gemini:** pon `provider: gemini` y un `model` de visión (p. ej. `gemini-2.0-flash`).
  **No** escribas la clave en el YAML. Expórtala como variable de entorno antes de
  arrancar la API (el SDK la recoge sola):

  ```powershell
  $env:GEMINI_API_KEY = "tu-clave"
  ```

  Cambiar de un proveedor a otro es **solo** editar el bloque `llm:` — nada más del
  sistema cambia.

---

## 3. Arrancar el sistema

Dos terminales (las dos desde la raíz del repo):

```powershell
# Terminal 1 — host del agente
uv run uvicorn api.main:app --reload      # queda escuchando en http://localhost:8000

# Terminal 2 — panel de control
uv run streamlit run ui/streamlit_app.py  # abre el navegador en http://localhost:8501
```

Comprobaciones rápidas:
- API viva: abre `http://localhost:8000/docs` (Swagger con todos los endpoints).
- UI viva: el panel carga y en la barra lateral el campo «API del agente» apunta a
  `http://localhost:8000`.

---

## 4. Operar desde la UI

Todo se hace desde el panel de Streamlit; la barra lateral controla y el área central
monitoriza.

### 4.1 Iniciar una sesión
1. En **«Nueva sesión»**, pega/edita la plantilla YAML (viene precargada con 2048).
2. Opcional: fija un `session_id` (si lo dejas vacío, la API asigna uno).
3. **▶️ Iniciar sesión.** La API compila el grafo, abre el almacén de traza y lanza el
   hilo de fondo. La sesión activa queda fijada en la UI.

### 4.2 Controles de la sesión activa
- **⏸️ Pausar / ▶️ Reanudar** — suspende/retoma el bucle entre ciclos (modo `auto`).
- **✅ Aprobar / ⛔ Rechazar** — solo modo `step`: ejecuta o salta la acción propuesta.
- **⏭️ Paso** — avanza un ciclo (equivale a aprobar la acción pendiente).
- **🛑 Abortar** — corta el bucle y **descarta** la sesión (cada sesión es independiente).

### 4.3 Monitorización (área central, auto-refresco configurable)
- **Cabecera de estado:** estado (`running`/`paused`/`awaiting_approval`/`done`/`error`/
  `stopped`), paso actual, contador de atasco y si espera aprobación.
- **Última decisión:** la tripleta del LLM — observación, razonamiento, acción (tipo +
  coordenadas/teclas), confianza y `done`.
- **Traza:** lista paginada de ciclos con miniatura del frame anotado, estado de ejecución
  (`ok`/`error`/`skipped`), proveedor, latencia y confianza.
  > Si la UI corre en un directorio distinto al de la API y no encuentra las miniaturas,
  > usa el campo **«Raíz de miniaturas»** para reapuntar a la carpeta `traces/`.

---

## 5. Modos de ejecución

- **`auto`** — el agente recorre el bucle solo hasta `done`, `max_steps` o que lo abortes.
  Si `verify` detecta que la pantalla no cambia durante `stuck_threshold` ciclos, dispara
  `recover` (segunda llamada al LLM para reflexionar y reintentar).
- **`step`** — el grafo **se interrumpe antes de ejecutar** cada acción. La UI la muestra
  y espera tu **Aprobar** (la ejecuta) o **Rechazar** (la salta y re-observa). Recomendado
  para la **primera sesión** de un juego nuevo: ves qué propone el modelo sin que toque el
  ratón hasta que lo autorizas.

---

## 6. Trazabilidad y resultados

Por cada ciclo se persiste una `TraceEntry` (qué percibió / qué razonó / qué ejecutó) y
una miniatura del frame anotado:

```
traces/
└─ <session_id>/
   ├─ trace_<session_id>.jsonl    # una línea JSON por ciclo
   └─ NNNN.png                    # miniatura del frame anotado de cada paso
```

La carpeta `traces/` se crea junto al proceso de la API. La UI lee de ahí vía
`/session/trace`; también puedes inspeccionar el `.jsonl` directamente.

---

## 7. API REST (para automatizar sin la UI)

Base: `http://localhost:8000`. Documentación interactiva en `/docs`.

| Método | Ruta | Cuerpo / parámetros | Qué hace |
|---|---|---|---|
| POST | `/session/start` | `{config}` **o** `{config_path}`, `session_id?` | Compila el grafo y lanza el bucle |
| POST | `/session/pause` | `{session_id}` | Pausa (modo auto) |
| POST | `/session/resume` | `{session_id}` | Reanuda |
| POST | `/session/step` | `{session_id}` | Avanza un ciclo (modo step) |
| POST | `/session/approve` | `{session_id, accepted}` | Ejecuta (`true`) o salta (`false`) la acción pendiente |
| POST | `/session/stop` | `{session_id}` | Aborta y descarta la sesión |
| GET | `/session/state` | `?session_id=` | Estado + última decisión |
| GET | `/session/trace` | `?session_id=&offset=&limit=` | Traza paginada |

`start` admite la config **en línea** (`config`, lo que hace la UI) o por **ruta a un
YAML** (`config_path`, p. ej. `configs/2048.yaml`). Exactamente uno de los dos.

Ejemplo (PowerShell):

```powershell
$body = @{ config_path = "configs/2048.yaml" } | ConvertTo-Json
$r = Invoke-RestMethod -Method Post -Uri http://localhost:8000/session/start `
       -ContentType "application/json" -Body $body
Invoke-RestMethod -Uri "http://localhost:8000/session/state?session_id=$($r.session_id)"
```

---

## 8. Seguridad y parada de emergencia

- **Failsafe de PyAutoGUI activo:** lleva el ratón a una **esquina de la pantalla** para
  abortar de golpe cualquier movimiento en curso (lanza una excepción que detiene la
  acción). Útil si el agente empieza a clicar donde no debe.
- **🛑 Abortar** en la UI (o `POST /session/stop`) corta el bucle de forma ordenada.
- El agente **mueve tu ratón y teclado de verdad**: no uses el equipo para otra cosa
  mientras una sesión `auto` está activa, y mantén el juego en primer plano.
- **Nunca** commitees claves: `GEMINI_API_KEY` va en variable de entorno / `.env`
  (gitignored), nunca en el YAML versionado.

---

## 9. Resolución de problemas

| Síntoma | Causa probable | Solución |
|---|---|---|
| La UI dice «No se pudo contactar con la API» | La API no está levantada o el puerto no coincide | Arranca uvicorn; revisa el campo «API del agente» en la barra lateral |
| Error 422 al iniciar sesión | YAML inválido (clave desconocida, bloque faltante, tipo erróneo) | Corrige el YAML; el detalle del error indica el campo |
| El agente clica fuera del tablero | `capture.region` mal calibrada o la ventana se movió | Recalibra la región (§2.1) y no muevas el navegador |
| `status: error` en la sesión | Fallo del proveedor (LM Studio caído, clave Gemini ausente/incorrecta) | Revisa el servidor LM Studio o `GEMINI_API_KEY`; mira el campo `error` del estado |
| El LLM devuelve JSON inválido a veces | Modelo local débil con esquemas estrictos | Ya hay retry/re-prompt automático; baja `temperature` y usa un modelo que respete `json_schema` |
| Atasco constante (`recover` repetido) | El modelo no progresa o la región no encuadra el juego | Revisa región/objetivo del prompt; prueba en modo `step` para ver qué propone |
| Las miniaturas no aparecen en la traza | La UI corre en otro directorio que la API | Rellena «Raíz de miniaturas» con la ruta a `traces/` |
| Fallo de TLS/SSL al salir a red | Python 3.13/3.14 con OpenSSL rota | Usa el Python 3.11 del sistema (ya forzado en `pyproject.toml`) |

---

## 10. Flujo recomendado para un juego nuevo

1. Crea `configs/<juego>.yaml` partiendo de [../configs/2048.yaml](../configs/2048.yaml):
   describe `game` (objetivo/mecánicas/reglas) y calibra `capture.region`.
2. Empieza en **`mode: step`** y `provider` local (LM Studio) para validar sin coste y sin
   que toque el ratón hasta aprobar.
3. Observa las primeras decisiones: ¿la observación describe bien el tablero? ¿la acción
   tiene sentido? Ajusta `region`/prompt si no.
4. Cuando las propuestas sean coherentes, cambia a **`mode: auto`** y deja que juegue,
   vigilando el contador de atasco y la traza.
5. Para cambiar de proveedor, edita **solo** el bloque `llm:` y reinicia la sesión.
