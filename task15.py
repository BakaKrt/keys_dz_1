import asyncio
import time

from openai.types import CompletionUsage
from cfg import CLIENT_KEY, LOCAL_API_URL
from openai import AsyncOpenAI

client = AsyncOpenAI(base_url=LOCAL_API_URL, api_key=CLIENT_KEY)

PROMPT = "Пользователь пишет: 'Я смотрю фильм на двух устройствах одновременно, но на втором устройстве качество падает до 480p. Это нормально или баг?' Дай развернутый ответ"
MODELS = ["qwen/qwen3.5-4b", "qwen/qwen3.5-9b"]

async def measure(model):
    print(f"\n=== Модель: {model} ===")

    # 1) Замер TTFT через поток
    start = time.perf_counter_ns()

    response = await client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": PROMPT}],
        stream=True,
        max_tokens=1,
        temperature=0.7
    )


    ttft_ms: int = 9999999
    # Обработка ответа
    async for chunk in response:
        if chunk.choices[0].delta.content is not None:
            end = time.perf_counter_ns()
            ttft_ms = int((end - start) / 1_000_000)
            break

    end:int = time.perf_counter_ns()
    print(f"время до первого токена в мс: {ttft_ms}")

    response = await client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": PROMPT}],
        stream=False,
        temperature=0.7
    )
    usage: CompletionUsage | None = response.usage
    if usage is None:
        return None, None, None, None

    input_tokens = usage.prompt_tokens
    output_tokens = usage.completion_tokens
    print(f"Входных токенов: {input_tokens}")
    print(f"Выходных токенов: {output_tokens}")

    llm_text: str | None = response.choices[0].message.content
    if llm_text is None:
        return None, None, None, None

    # 3) Теоретическая стоимость (пример: цены OpenAI GPT-4o mini, 1M токенов)
    # цена за входные: $0.15, за выходные: $0.60 (для примера)
    price_in_usd = (input_tokens / 1e6 * 0.15) + (output_tokens / 1e6 * 0.60)
    usd_to_rub = 90  # примерный курс
    cost_rub = price_in_usd * usd_to_rub
    print(f"Теоретическая стоимость (по ценам GPT-4o mini): {cost_rub:.4f} руб.")

    # 4) Вывод ответа для субъективной оценки качества
    print("\nОтвет модели:")
    print(llm_text)
    return llm_text, input_tokens, output_tokens, ttft_ms

async def main(model_name:str):
    #for model in MODELS:
    await measure(model_name)

if __name__ == "__main__":
    asyncio.run(main(MODELS[0]))
