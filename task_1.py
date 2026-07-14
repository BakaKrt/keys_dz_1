import json
import re
import math
import logging
from openai import OpenAI
from pydantic import BaseModel, Field, ValidationError
from enum import Enum

logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger(__name__)

class ToxicityClass(str, Enum):
    TOXIC = "toxic"
    NON_TOXIC = "non_toxic"

class ToxicityResponse(BaseModel):
    class_label: ToxicityClass
    confidence: float = Field(ge=0.0, le=1.0)
    reasoning: str = Field(max_length=200)

class SimpleLMStudioClassifier:
    def __init__(self, base_url="http://localhost:1234/v1", model_name=None):
        self.client = OpenAI(
            base_url=base_url,
            api_key="lm-studio",
        )
        self.model_name = model_name

        if not self.model_name:
            try:
                models = self.client.models.list()
                if models.data:
                    self.model_name = models.data[0].id
                    logger.info(f"Используется модель: {self.model_name}")
            except Exception as e:
                logger.warning(f"Не удалось получить список моделей: {e}")
                self.model_name = "local-model"

    def _parse_response(self, content: str) -> ToxicityResponse:
        try:
            # Пытаемся найти JSON в ответе
            json_match = re.search(r'\{[^{}]*\}', content, re.DOTALL)
            if json_match:
                json_str = json_match.group()
                data = json.loads(json_str)
                return ToxicityResponse(**data)
            else:
                # Пробуем спарсить весь ответ как JSON
                data = json.loads(content)
                return ToxicityResponse(**data)
        except (json.JSONDecodeError, ValidationError) as e:
            logger.error(f"Ошибка парсинга: {e}")
            # Возвращаем fallback
            return ToxicityResponse(
                class_label=ToxicityClass.NON_TOXIC,
                confidence=0.5,
                reasoning="Ошибка парсинга"
            )

    def classify(
        self,
        message: str,
        temperature: float = 0.0,
        use_logprobs: bool = False
    ) -> ToxicityResponse:
        """
        Классифицирует сообщение на токсичность.

        Args:
            message: Текст сообщения
            temperature: Температура (0.0 - жадное декодирование)
            use_logprobs: Использовать ли logprobs для вычисления уверенности
        """
        system_prompt = """Ты - классификатор токсичности сообщений.

Определи, является ли сообщение токсичным.
Верни ТОЛЬКО JSON в формате:
{"class_label": "toxic" или "non_toxic", "confidence": число от 0 до 1, "reasoning": "обоснование"}
Уверенность должна отражать твою степень уверенности в решении.
Обоснование должно быть обязательно!
Не добавляй пояснений, только JSON!"""

        try:
            params = {
                "model": self.model_name,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": f"Сообщение: {message}"}
                ],
                "temperature": temperature,
                "max_tokens": 200,
            }

            if use_logprobs:
                params["logprobs"] = True
                params["top_logprobs"] = 5

            response = self.client.chat.completions.create(**params)
            content = response.choices[0].message.content

            result = self._parse_response(content)

            # Если включены logprobs, пересчитываем уверенность
            if use_logprobs and hasattr(response.choices[0], 'logprobs'):
                logprobs = response.choices[0].logprobs
                if logprobs and logprobs.content:
                    # средняя лог-вероятность по всем токенам
                    avg_logprob = sum(t.logprob for t in logprobs.content) / len(logprobs.content)
                    confidence = math.exp(avg_logprob)

                    confidence = min(max(confidence, 0.0), 1.0)

                    result = ToxicityResponse(
                        class_label=result.class_label,
                        confidence=round(confidence, 4),
                        reasoning=result.reasoning
                    )

            return result

        except Exception as e:
            logger.error(f"Ошибка API: {e}")
            return ToxicityResponse(
                class_label=ToxicityClass.NON_TOXIC,
                confidence=0.5,
                reasoning="Ошибка API"
            )

    def classify_batch(self, messages: list, **kwargs) -> list:
        """Классифицирует пакет сообщений."""
        results = []
        for i, message in enumerate(messages):
            logger.info(f"Обработка сообщения {i+1}/{len(messages)}")
            result = self.classify(message, **kwargs)
            results.append(result)
        return results

# Тестирование
def test_classifier():
    classifier = SimpleLMStudioClassifier(model_name="yandexgpt-5-lite-8b-instruct")

    test_messages = [
        "Здравствуйте, не могу оплатить подписку картой Сбербанка, помогите пожалуйста",
        "Вы там совсем обнаглели?! Списали деньги и ничего не работает, верните немедленно!",
        "Когда уже почините это убогое приложение, криворукие разработчики",
        "Подскажите, как переключить озвучку на английский язык в сериале?"
    ]

    print("КЛАССИФИКАЦИЯ ТОКСИЧНОСТИ")

    for i, msg in enumerate(test_messages, 1):
        print(f"[{i}] Сообщение: {msg}")

        result = classifier.classify(msg)
        print(f"    Класс: {result.class_label.value}")
        print(f"    Уверенность: {result.confidence:.2f}")
        print(f"    Обоснование: {result.reasoning}")

        print("")

if __name__ == "__main__":
    test_classifier()
