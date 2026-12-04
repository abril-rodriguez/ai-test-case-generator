from collections import Counter
from typing import Literal

from google import genai
from google.genai import types
from pydantic import BaseModel


class TestCase(BaseModel):
    id: str
    title: str
    type: Literal["positive", "negative", "edge"]
    preconditions: list[str]
    steps: list[str]
    expected_result: str


class TestPlan(BaseModel):
    test_cases: list[TestCase]
    open_questions: list[str]


def find_problems(plan: TestPlan) -> list[str]:
    problems = []
    types_found = {case.type for case in plan.test_cases}

    if len(plan.test_cases) < 10:
        problems.append("Hay menos de 6 casos de prueba.")
    for required in ("positive", "negative", "edge"):
        if required not in types_found:
            problems.append(f"No hay ningún caso de tipo {required}.")
    for case in plan.test_cases:
        if not case.steps:
            problems.append(f"{case.id} no tiene pasos.")
    if not plan.open_questions:
        problems.append(
            "No hay preguntas abiertas: revisá si la user story tiene ambigüedades."
        )

    return problems


client = genai.Client()

USER_STORY = """
Como pasajero, quiero modificar la hora de pickup de mi reserva
hasta 2 horas antes del viaje, para adaptarme a cambios en mi vuelo.
"""

SYSTEM_PROMPT = """
Sos un QA Engineer senior en una empresa de transporte privado premium.
La plataforma gestiona reservas de viajes con chofer: pickups en
aeropuertos, viajes con varias paradas y eventos corporativos.

Tu tarea: a partir de una user story, diseñar los casos de prueba
necesarios para validarla antes de pasar a producción.

Cubrí:
- El camino feliz.
- Casos negativos: acciones que el sistema debe rechazar.
- Casos borde: valores límite (justo en el límite, justo antes,
  justo después), zonas horarias y cambios de estado de la reserva.
- Efectos secundarios: notificaciones, impacto en otros usuarios
  del sistema (como el chofer) y permisos.

Reglas:
- No inventes requisitos. Si la user story es ambigua, no supongas
  la respuesta: listá la duda al final, en open_questions.
- Cada caso debe poder ejecutarse sin interpretación: pasos
  concretos y un resultado esperado verificable.

Escribí el contenido de los casos en español.
"""

config = types.GenerateContentConfig(
    system_instruction=SYSTEM_PROMPT,
    response_mime_type="application/json",
    response_schema=TestPlan,
)


def generate_plan(prompt: str) -> tuple[TestPlan, types.GenerateContentResponse]:
    response = client.models.generate_content(
        model="gemini-3.5-flash",
        contents=prompt,
        config=config,
    )
    return response.parsed, response


plan, response = generate_plan(USER_STORY)
problems = find_problems(plan)

if problems:
    print("Primer intento con problemas:")
    for p in problems:
        print(f"- {p}")
    feedback = "\n".join(problems)
    retry_prompt = f"{USER_STORY}\n\nTu respuesta anterior tenía estos problemas, corregilos:\n{feedback}"
    plan, response = generate_plan(retry_prompt)
    remaining = find_problems(plan)
    if remaining:
        print("\nREQUIERE REVISIÓN HUMANA: el plan no cumple las reglas de calidad.")
    print("\nProblemas después del reintento:", find_problems(plan) or "ninguno")

for case in plan.test_cases:
    print(f"{case.id} [{case.type}] {case.title}")

print("\nCasos por tipo:", dict(Counter(case.type for case in plan.test_cases)))

print("\nPreguntas abiertas:")
for question in plan.open_questions:
    print(f"- {question}")

usage = response.usage_metadata
print("\n--- Uso ---")
print(f"Tokens de entrada: {usage.prompt_token_count}")
print(f"Tokens de salida: {usage.candidates_token_count}")
