import asyncio
import time

from openai.types import CompletionUsage
from cfg import CLIENT_KEY, LOCAL_API_URL
from openai import AsyncOpenAI

client = AsyncOpenAI(base_url=LOCAL_API_URL, api_key=CLIENT_KEY)

PROMPT = "Пользователь пишет: 'Я смотрю фильм на двух устройствах одновременно, но на втором устройстве качество падает до 480p. Это нормально или баг?' Дай развёрнутый ответ."

class ModelAndPrice:
    def __init__(self, model: str, inp_cost: float, output_cost:float) -> None:
        self.model = model
        self.in_cost = inp_cost
        self.out_cost = output_cost

MODELS: list[ModelAndPrice] = [
    ModelAndPrice("qwen/qwen3.5-4b", 0.004, 0.02),
    ModelAndPrice("qwen/qwen3.5-9b", 0.016, 0.024),
]

async def measure(model:str, inpt_cost:float, output_cost: float):
    print(f"\n=== Модель: {model} ===")

    start = time.perf_counter_ns()

    response = await client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": PROMPT}],
        stream=True,
        max_tokens=1,
        temperature=0.7
    )


    ttft_ms: int = 9999999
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
    print(f"Входных токенов:   {input_tokens}, стоимость: {input_tokens/1000}*{inpt_cost}={input_tokens * inpt_cost / 1000}р")
    print(f"Выходных токенов: {output_tokens}, стоимость: {output_tokens/1000}*{output_cost}={output_tokens * output_cost / 1000}р")

    llm_text: str | None = response.choices[0].message.content
    if llm_text is None:
        return None, None, None, None

    print(f"ответ модели: {llm_text}")


async def main(model: ModelAndPrice):
    await measure(model.model, model.in_cost, model.out_cost)

if __name__ == "__main__":
    asyncio.run(main(MODELS[1]))
