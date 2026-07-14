from enum import Enum

from openai import OpenAI
from pydantic import BaseModel

from cfg import CLIENT_KEY, LOCAL_API_URL


class CategoryEnum(str, Enum):
    billing = "billing"
    playback = "playback"
    account = "account"
    recommendation = "recommendation"
    other = "other"

class ClassificationResponse(BaseModel):
    category: CategoryEnum
    confidence: float          # от 0 до 1
    short_reason: str          # краткое обоснование

schema = ClassificationResponse.model_json_schema()

response_format = {
    "type": "json_schema",
    "json_schema": {
        "name": "classification_response",
        "schema": schema
    }
}

client = OpenAI(
    base_url=LOCAL_API_URL,
    api_key=CLIENT_KEY
)

def classify(text: str):
    messages = [
        {"role": "system", "content": "Ты – классификатор обращений пользователей. Ответь строго в формате JSON, следуя схеме."},
        {"role": "user", "content": text}
    ]

    response = client.chat.completions.create(
        model="yandexgpt-5-lite-8b-instruct",
        messages=messages,
        response_format=response_format,
        temperature=0.0
    )

    content = response.choices[0].message.content
    try:
        parsed = ClassificationResponse.model_validate_json(content)
        return parsed
    except Exception as e:
        print(f"Ошибка парсинга для текста '{text}': {e}")
        print("Сырой ответ:", content)
        return None

queries = [
    "Списали деньги дважды, верните переплату",
    "Фильм тормозит каждые 10 минут на Smart TV",
    "Посоветуйте что-то похожее на Во все тяжкие",
    "Не могу сменить пароль, кнопка не реагирует"
]

for q in queries:
    result = classify(q)
    if result:
        print(f"Запрос: {q}")
        print(result.model_dump_json(indent=2))
        print()
