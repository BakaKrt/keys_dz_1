from openai import OpenAI

from cfg import GENERATION_SEED

PROMPT: str = "Порекомендуй пользователю 3 фильма для вечернего просмотра в жанре научная фантастика. Добавь краткое описание каждого."
LOCAL_API_URL = "http://localhost:1234/v1"
MODEL_NAME = "qwen/qwen2.5-vl-3b"


def create_chat_completion(client: OpenAI, user_prompt: str, model_name:str, system_prompt: str = "", temperature: float = 0.7, top_p: float = 0.95, rep_penalty: float = 1.1) -> str:
    result = client.chat.completions.create(
        model = model_name,
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        temperature=temperature,
        max_tokens=500,
        max_completion_tokens=1000,
        top_p=top_p,
        seed=GENERATION_SEED,
        extra_body={
            "repetition_penalty": rep_penalty
        }
    )
    msg: str | None = result.choices[0].message.content
    if msg is not None:
        return msg
    return ""

def main():
    client: OpenAI = OpenAI(base_url=LOCAL_API_URL, api_key="lm-studio")

    temperatures: list[float] = [0.1, 0.7, 1.5]
    top_ps: list[float] = [0.1, 0.5, 0.95]
    rep_penalties: list[float] = [1.0, 1.3, 1.8]

    try:
        for temp in temperatures:
            generated_text = create_chat_completion(client, PROMPT, MODEL_NAME, temperature=temp)
            print(f"ответ модели при temp: {temp}: \n{generated_text}")

        for top_p in top_ps:
            generated_text = create_chat_completion(client,PROMPT, MODEL_NAME, top_p=top_p)
            print(f"ответ модели при top_p: {top_p}: \n{generated_text}")

        for penalty in rep_penalties:
            generated_text = create_chat_completion(client, PROMPT, MODEL_NAME, rep_penalty=penalty)
            print(f"ответ модели при penalty: {penalty}: \n{generated_text}")

    except Exception as e:
        print(e)


if __name__ == "__main__":
    main()
