from openai import OpenAI
from openai.types.chat import ChatCompletionMessageParam
from typing import List
from cfg import CLIENT_KEY, LOCAL_API_URL

client = OpenAI(base_url=LOCAL_API_URL, api_key=CLIENT_KEY)

MODEL_NAME: str = "qwen/qwen3.5-4b"
SYSTEM_PROMPT: str = "Ты ассистент сервиса Кинопоток и занимаешься помощью по возникшим вопросам при использовании этого сервиса. Постарайся отвечать ёмко, но довольно кратко."
USER_MSGS: list[str] = [
    "У меня подписка Премиум, но я не вижу фильм Дюна 2 в каталоге. Почему?",
    "А когда он там появится?",
    "Тогда порекомендуй что-то похожее, пока жду"
]


def main():
    history: List[ChatCompletionMessageParam] = [
        {"role": "system", "content": SYSTEM_PROMPT}
    ]

    for USER_MSG in USER_MSGS:
        history.append({"role": "user", "content": USER_MSG})

        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=history,
        )

        llm_response = response.choices[0].message
        print(f"Ассистент: {llm_response.content}")

        history.append(llm_response)  # type: ignore

    print(history)

if __name__ == "__main__":
    main()
