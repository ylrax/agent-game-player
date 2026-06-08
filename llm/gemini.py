"""Adaptador `VisionLLM` para Gemini (SDK oficial `google-genai`), Fase 2.

Implementa la interfaz `VisionLLM` de [base.py](base.py) usando `google.genai`. La
imagen viaja como `types.Part.from_bytes` y la salida estructurada se fuerza con
`response_schema=AgentDecision` + `response_mime_type="application/json"`. Igual que el
adaptador de LM Studio, valida contra el esquema común `AgentDecision`, de modo que el
grafo, el ejecutor y la traza son idénticos para ambos proveedores. Es el *único* sitio
que conoce el SDK de Gemini (regla dura de CLAUDE.md). La `api_key` llega desde la
configuración (en la práctica desde `.env`, nunca commiteada).
"""

from __future__ import annotations

from google import genai
from google.genai import types

from llm.base import AgentDecision


class GeminiVisionLLM:
    """`VisionLLM` sobre Gemini con salida estructurada vía `response_schema`."""

    def __init__(
        self,
        model: str,
        api_key: str | None,
        *,
        temperature: float = 0.2,
    ) -> None:
        self.client = genai.Client(api_key=api_key)
        self.model = model
        self.temperature = temperature

    def decide(
        self, *, image_png: bytes, system_prompt: str, context: str
    ) -> AgentDecision:
        resp = self.client.models.generate_content(
            model=self.model,
            contents=[
                context,
                types.Part.from_bytes(data=image_png, mime_type="image/png"),
            ],
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=self.temperature,
                response_mime_type="application/json",
                response_schema=AgentDecision,
            ),
        )
        return AgentDecision.model_validate_json(resp.text)
