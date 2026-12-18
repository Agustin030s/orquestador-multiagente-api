"""Nodos del grafo.

- supervisor_agent: decide a quién delegar (Sonnet + guardrails deterministas).
- research_agent / analyst_agent: especialistas ReAct con herramientas (Haiku).
- synthesizer_agent: redacta la respuesta con citas (Sonnet, sin herramientas).
- validator_agent: reglas deterministas + juez LLM antes de terminar (Haiku).
- base: piezas compartidas (bucle ReAct, extracción estructurada, grounding).
"""
