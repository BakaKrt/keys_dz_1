import asyncio
from openai import AsyncOpenAI

LOCAL_API_URL = "http://localhost:1234/v1"
CLIENT_KEY = "lm-studio"
MODEL_NAME = "google/gemma-3-1b"

client = AsyncOpenAI(base_url=LOCAL_API_URL, api_key=CLIENT_KEY)


async def stream_response():
    prompt = "Пользователь жалуется, что фильм останавливается каждые 5 минут и показывает буферизацию. Составь пошаговую инструкцию по решению проблемы."
    print(f"Запрос: {prompt}\n")

    full_response = ""
    print("Ответ модели (потоковый вывод):")

    try:
        stream = await client.chat.completions.create(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.7,
            stream=True
        )

        async for chunk in stream:
            content = chunk.choices[0].delta.content
            if content is not None:
                print(content, end="", flush=True)
                full_response += content
        return full_response

    except Exception as e:
        print(f"{type(e).__name__}: {e}")
        return None


if __name__ == "__main__":
    asyncio.run(stream_response())
