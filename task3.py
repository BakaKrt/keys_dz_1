from openai import OpenAI
from jinja2 import Template

prompt_blueprint: str = """
    ты агент техподдержки сервиса "КиноПоток". К тебе обращается пользователь: {{user_name}},
    с типом подписки: {{subscription_type}},
    категория проблемы: {{issue_category}}
    устройство: {{device}}. Твоя задача помочь ему и ответить только на русском языке! (отвечай правдоподобно, хоть ты и находишься на тестовом стенде)
"""

template: Template = Template(prompt_blueprint)
contexts: list[dict[str, str]] = [
    {
        "user_name": "Алексей",
        "subscription_type": "Базовая",
        "issue_category": "оплата",
        "device": "смартфон",
    },
    {
        "user_name": "Мария",
        "subscription_type": "Премиум",
        "issue_category": "проблема воспроизведения",
        "device": "Smart TV",
    },
]


def main():
    LOCAL_API_URL = "http://localhost:1234/v1"

    client: OpenAI = OpenAI(base_url=LOCAL_API_URL, api_key="lm-studio")

    for prompt in contexts:
        rendered_prompt = template.render(prompt)
        print(rendered_prompt)

        try:

            chat_completion = client.chat.completions.create(
                model = "google/gemma-3-1b",
                messages = [
                    {"role": "system", "content": rendered_prompt},
                    {"role": "user", "content": "Я не понимаю, как мне исправить проблему с оплатой?"}
                ],
                temperature=0.7,
                max_tokens=500
            )

            generated_text = chat_completion.choices[0].message.content
            print(f"ответ модели:\n{generated_text}")
        except Exception as e:
            print(e)


if __name__ == "__main__":
    main()
