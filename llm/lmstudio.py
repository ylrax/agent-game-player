"""Adaptador `VisionLLM` para LM Studio (API compatible con OpenAI), Fase 2.

Implementa la interfaz `VisionLLM` de [base.py](base.py) contra un servidor local
LM Studio usando el cliente oficial de OpenAI. Codifica la imagen como *data URI*
base64 en un mensaje multimodal y fuerza la salida con `response_format=json_schema`
(el esquema de `AgentDecision`). La validación contra el esquema común vive aquí; los
modelos débiles (Gemma 12B) se complementan con el `RetryingVisionLLM` (ver
[retry.py](retry.py)). Este adaptador es el *único* sitio que conoce el SDK de OpenAI
(regla dura de CLAUDE.md).
"""

from __future__ import annotations

import base64

from openai import OpenAI

from llm.base import AgentDecision


class LMStudioVisionLLM:
    """`VisionLLM` sobre LM Studio (OpenAI-compatible) con salida `json_schema`."""

    def __init__(
        self,
        base_url: str | None,
        model: str,
        *,
        api_key: str = "lm-studio",
        temperature: float = 0.2,
    ) -> None:
        self.client = OpenAI(base_url=base_url, api_key=api_key)
        self.model = model
        self.temperature = temperature

    def decide(
        self, *, image_png: bytes, system_prompt: str, context: str
    ) -> AgentDecision:
        b64 = base64.b64encode(image_png).decode()
        resp = self.client.chat.completions.create(
            model=self.model,
            temperature=self.temperature,
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "AgentDecision",
                    "schema": AgentDecision.model_json_schema(),
                },
            },
            messages=[
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": context},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/png;base64,{b64}"},
                        },
                    ],
                },
            ],
        )
        return AgentDecision.model_validate_json(resp.choices[0].message.content)
