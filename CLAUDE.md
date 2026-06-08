# Agente autónomo de juegos — convenciones del proyecto

## Qué construimos
Agente local que juega juegos casuales / por turnos en navegador (Windows)
capturando una región fija de pantalla y razonando con un LLM multimodal.
El diseño completo está en `docs/arquitectura-agente-juegos.md`.
**LEE ese fichero antes de implementar cualquier módulo** y respeta sus contratos.

## TIER 1 — Reglas duras (comprobar antes de cada acción)
- Stack obligatorio: **Python 3.11**, **LangGraph**, **Streamlit**, **FastAPI**. Gestor de entorno: **uv**.
  > Nota: se bajó de 3.14 a 3.11 porque los builds de python-build-standalone (uv)
  > para 3.13/3.14 empaquetan una OpenSSL 3.5.5 que aborta en Windows al crear un
  > `SSLContext` (`no OPENSSL_Applink`), rompiendo cualquier salida a red (LM Studio,
  > Gemini). El 3.11 del sistema sí funciona; `tool.uv.python-preference = "only-system"`
  > lo fuerza. El código no usa nada exclusivo de >3.11.
- El LLM se accede SIEMPRE a través de la interfaz `VisionLLM` (`llm/base.py`).
  Prohibido llamar a SDKs de OpenAI/Gemini fuera de sus adaptadores.
- Salida del LLM SIEMPRE validada contra el esquema Pydantic `AgentDecision`.
- Las acciones usan coordenadas **normalizadas [0,1]**. El mapeo a píxeles de
  pantalla vive ÚNICAMENTE en `ActionExecutor`.
- El bucle del agente vive en **FastAPI**, NUNCA dentro de Streamlit.
  Streamlit es cliente fino: solo llama a la API y pinta estado/traza.
- No introducir visión por computador clásica salvo el *Set-of-Marks* opcional
  descrito en el spec (§3), y solo si se activa por configuración.
- Nunca commitear claves. `GEMINI_API_KEY` y demás van en `.env` (gitignored).

## Convenciones
- Pydantic v2 para todos los esquemas (`AgentDecision`, `Action`, `GameConfig`, `TraceEntry`).
- Tipado estático en todas las firmas públicas.
- Una responsabilidad por módulo, siguiendo el árbol de `docs/arquitectura-agente-juegos.md`.
- Trazabilidad media: una `TraceEntry` por ciclo en JSONL + miniatura. Sin logging exhaustivo.

## Comandos
- Instalar deps:  `uv sync`
- Arrancar API:   `uv run uvicorn api.main:app --reload`
- Arrancar UI:    `uv run streamlit run ui/streamlit_app.py`
- Tests:          `uv run pytest -q`

## Flujo de trabajo
- Trabaja **por fases** (ver `plan.md`). No implementes todo de una vez.
- Antes de tocar un módulo, confirma su contrato contra `docs/arquitectura-agente-juegos.md`.
- Al terminar cada fase: tests verdes.
- Si una decisión no está cubierta por el spec, **pregunta antes de improvisar**.
- No comitees
