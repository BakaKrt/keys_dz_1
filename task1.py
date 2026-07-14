import openai
from openai.pagination import SyncPage
from openai.types.chat import ChatCompletion
from openai.types.model import Model  # Полезно для работы с переменными окружения


class MyChat:
    def __init__(self, client: "OpenAIClient", model: str, system_prompt: str) -> None:
        self.client: OpenAIClient = client
        self.model: str = model
        self.system_prompt: str = system_prompt

    def chat(self, user_prompt: str) -> str | None:
        result: ChatCompletion = self.client.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": self.system_prompt,
                },
                {
                    "role": "user",
                    "content": user_prompt,
                },
            ],
            temperature=0.7,
            max_tokens=1000,
        )

        return result.choices[0].message.content


class OpenAIClient:
    def __init__(self, base_url: str, api_key: str) -> None:
        self.client: openai.OpenAI = openai.OpenAI(base_url=base_url, api_key=api_key)

    def update_models(self) -> None:
        self.models: SyncPage[Model] = self.client.models.list()


def main() -> None:
    try:
        client: OpenAIClient = OpenAIClient(
            "https://openrouter.ai/api/v1",

        )
        # client.update_models()

        chat: MyChat = MyChat(client, "openrouter/free", "")
        result = chat.chat(
            "Какие тарифные планы подписки существуют у онлайн-кинотеатров? Перечисли типичные варианты"
        )
        print(result)

    except Exception as e:
        print(f"Произошла ошибка подключения или запроса: {e}")


if __name__ == "__main__":
    main()
