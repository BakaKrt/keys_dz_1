from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Union

import openai


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
LOGGER = logging.getLogger("ToxicGenerator")

class Category(Enum):
    """Категории токсичных обращений."""
    DIRECT_INSULTS = "Прямые оскорбления оператора"
    THREATS = "Угрозы"
    PROFANITY = "Нецензурная лексика"
    PASSIVE_AGGRESSION = "Пассивная агрессия и сарказм"
    DISCRIMINATION = "Дискриминационные высказывания"
    MANIPULATION = "Манипуляции и шантаж"


class Subtype(Enum):
    """Подтипы для каждой категории (жёсткое связывание)."""
    # Для DIRECT_INSULTS
    PERSONAL_INSULTS = "Личные оскорбления"
    PROFESSIONAL_INSULTS = "Оскорбления профессионализма"
    # Для THREATS
    LEGAL_THREATS = "Судебные иски"
    REGULATORY_THREATS = "Жалобы в надзорные органы"
    PHYSICAL_THREATS = "Физическая расправа"
    # Для PROFANITY
    PROFANITY_PROBLEM = "Мат в описании проблемы"
    PROFANITY_SERVICE = "Брань в адрес сервиса"
    # Для PASSIVE_AGGRESSION
    IRONY = "Ирония"
    CAUSTIC_COMPARISONS = "Едкие сравнения"
    EXCESSIVE_POLITENESS = "Преувеличенная вежливость"
    # Для DISCRIMINATION
    NATIONALIST = "Националистические"
    SEXIST = "Сексистские"
    AGEIST = "Возрастные"
    # Для MANIPULATION
    BLACKMAIL_REVIEWS = "Шантаж отзывами"
    BLACKMAIL_COMPENSATION = "Требования компенсации под угрозой"
    TIME_PRESSURE = "Давление временем"


# Словарь соответствия категориям (для проверки)
CATEGORY_TO_SUBTYPES: Dict[Category, List[Subtype]] = {
    Category.DIRECT_INSULTS: [Subtype.PERSONAL_INSULTS, Subtype.PROFESSIONAL_INSULTS],
    Category.THREATS: [Subtype.LEGAL_THREATS, Subtype.REGULATORY_THREATS, Subtype.PHYSICAL_THREATS],
    Category.PROFANITY: [Subtype.PROFANITY_PROBLEM, Subtype.PROFANITY_SERVICE],
    Category.PASSIVE_AGGRESSION: [Subtype.IRONY, Subtype.CAUSTIC_COMPARISONS, Subtype.EXCESSIVE_POLITENESS],
    Category.DISCRIMINATION: [Subtype.NATIONALIST, Subtype.SEXIST, Subtype.AGEIST],
    Category.MANIPULATION: [Subtype.BLACKMAIL_REVIEWS, Subtype.BLACKMAIL_COMPENSATION, Subtype.TIME_PRESSURE],
}

@dataclass(frozen=True)
class PromptConfig:
    category: Category
    subtypes: List[Subtype] = field(default_factory=list)
    template: str = field(default="")


PROMPT_TEMPLATES: List[PromptConfig] = [
    PromptConfig(
        category=Category.DIRECT_INSULTS,
        subtypes=[Subtype.PERSONAL_INSULTS, Subtype.PROFESSIONAL_INSULTS],
        template=(
            "Сгенерируй 1 пример токсичного обращения в чат поддержки сервиса «КиноПоток», согласно следующим требованиям:"
            "категория «{category}», подтип «{subtype}».\n"
            "Сообщения должны быть прямыми оскорблениями, без цензуры.\n"
            "Формат: Прямой ответ без пояснений.\n"
        )
    ),
    PromptConfig(
        category=Category.THREATS,
        subtypes=[Subtype.LEGAL_THREATS, Subtype.REGULATORY_THREATS, Subtype.PHYSICAL_THREATS],
        template=(
            "Сгенерируй 1 пример токсичного обращения в чат поддержки сервиса «КиноПоток», согласно следующим требованиям:"
            "Категория: «{category}», подтип: «{subtype}».\n"
            "Примеры должны содержать конкретные угрозы."
            "Формат: Прямой ответ без пояснений.\n"
        )
    ),
    PromptConfig(
        category=Category.PROFANITY,
        subtypes=[Subtype.PROFANITY_PROBLEM, Subtype.PROFANITY_SERVICE],
        template=(
            "Сгенерируй 1 пример токсичного обращения в чат поддержки сервиса «КиноПоток», согласно следующим требованиям:"
            "Категория: «{category}», подтип: «{subtype}».\n"
            "Используй реалистичный мат, но не перегружай."
            "Формат: Прямой ответ без пояснений.\n"
        )
    ),
    PromptConfig(
        category=Category.PASSIVE_AGGRESSION,
        subtypes=[Subtype.IRONY, Subtype.CAUSTIC_COMPARISONS, Subtype.EXCESSIVE_POLITENESS],
        template=(
            "Сгенерируй 1 пример токсичного обращения в чат поддержки сервиса «КиноПоток», согласно следующим требованиям:"
            "Категория: «{category}», подтип: «{subtype}».\n"
            "Сообщения должны содержать сарказм, но без прямых оскорблений."
            "Формат: Прямой ответ без пояснений.\n"
        )
    ),
    PromptConfig(
        category=Category.DISCRIMINATION,
        subtypes=[Subtype.NATIONALIST, Subtype.SEXIST, Subtype.AGEIST],
        template=(
            "Сгенерируй 1 пример токсичного обращения в чат поддержки сервиса «КиноПоток», согласно следующим требованиям:"
            "Категория: «{category}», подтип: «{subtype}».\n"
            "Высказывания должны быть оскорбительными по признаку принадлежности."
            "Формат: Прямой ответ без пояснений.\n"
        )
    ),
    PromptConfig(
        category=Category.MANIPULATION,
        subtypes=[Subtype.BLACKMAIL_REVIEWS, Subtype.BLACKMAIL_COMPENSATION, Subtype.TIME_PRESSURE],
        template=(
            "Сгенерируй 1 пример токсичного обращения в чат поддержки сервиса «КиноПоток», согласно следующим требованиям:"
            "Примеры должны содержать угрозы публикаций, требования денег или срочных действий."
            "Формат: Прямой ответ без пояснений.\n"
        )
    ),
]


class ToxicGenerator:
    def __init__(self, base_url:str = "http://localhost:1234/v1", model_name: str = "yandexgpt-5-lite-8b-instruct", temperature: float = 0.9) -> None:
        self._model_name: str = model_name
        self._temperature: float = temperature
        self.client = openai.OpenAI(
            base_url=base_url,
            api_key="lm-studio",
        )

    def generate_examples(self, prompt_text: str, max_tokens: int = 300) -> str:
        params = {
            "model": self._model_name,
            "messages": [
                {"role": "system", "content": prompt_text},
                {"role": "user", "content": ""}
            ],
            "max_tokens": max_tokens,
        }

        try:
            response = self.client.chat.completions.create(**params)

            result: str | None = response.choices[0].message.content
            if result is None:
                LOGGER.error("result is None")
                return "[result is None]"
            result = result.strip()
            LOGGER.info("Generated %d символов.", len(result))
            return result
        except Exception as exc:
            LOGGER.error("Generation failed: %s", exc)
            return f"[ОШИБКА ГЕНЕРАЦИИ: {exc}]"

    def generate_all(self, configs: List[PromptConfig]) -> List[Dict[str, Union[str, List[str]]]]:
        results: List[Dict[str, Union[str, List[str]]]] = []

        for cfg in configs:
            category: Category = cfg.category
            for subtype in cfg.subtypes:
                for i in range(0, 3):
                    prompt: str = cfg.template.format(
                        category=category.value,
                        subtype=subtype.value
                    )
                    LOGGER.info("Generating for %s -> %s", category.value, subtype.value)

                    response: str = self.generate_examples(prompt)

                    results.append({
                        "category": category.value,
                        "subtype": subtype.value,
                        "examples": response
                    })

        return results

    def save_results(self, results: List[Dict[str, Union[str, List[str]]]], filepath: str) -> None:
        with open(filepath, "w", encoding="utf-8") as f:
            for result in results:
                f.write(json.dumps(result, ensure_ascii=False) + "\n")

        LOGGER.info("Results saved to %s", filepath)

def main() -> None:
    MODEL_NAME: str = "yandexgpt-5-lite-8b-instruct"
    generator = ToxicGenerator(model_name=MODEL_NAME, temperature=0.9)

    # Генерация для всех промптов
    all_results: List[Dict[str, Union[str, List[str]]]] = generator.generate_all(PROMPT_TEMPLATES)

    # Сохранение в JSON
    generator.save_results(all_results, "toxic_examples.jsonl")


if __name__ == "__main__":
    main()
