from openai import OpenAI
from openai.types.chat import ChatCompletion

from cfg import CLIENT_KEY, LOCAL_API_URL

client = OpenAI(base_url=LOCAL_API_URL, api_key=CLIENT_KEY)

MODEL_NAME: str = "yandexgpt-5-lite-8b-instruct"
SYSTEM_PROMPT: str = "Ты классификатор сервиса технической поддержки сервиса Кинопоток. Твоя задача - классифицировать под какую категорию попадает вопрос пользователя. Есть следующие категории, ты должна выбрать только одну, которая подходит под обращение пользователя: оплата, воспроизведение, аккаунт, рекомендации, другое. Ты должна ответить единственным словом - подходящей категорией"
USER_MSGS: list[str] = [
    "Списали деньги два раза за один месяц",
    "Не могу войти в аккаунт, пишет неверный пароль",
    "Посоветуйте что-нибудь похожее на Интерстеллар",
    "Видео тормозит на телефоне при подключении через мобильный интернет",
    "Как поменять язык субтитров?"
]

def get_msg_from_llm(system_prompt:str, user_prompt:str) -> str:
    response: ChatCompletion  = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        temperature=0.0,
        seed=42
    )

    llm_response: str | None = response.choices[0].message.content
    if llm_response is None:
        return ""

    return llm_response

def zero_shot(prompt:str) -> str:
    return get_msg_from_llm(SYSTEM_PROMPT, prompt)

def few_shot(prompt:str) -> str:
    app: str = "Например. Пользователь: 'При открытии приложения всё время выбрасывает из аккаунта'. Твой ответ: 'аккаунт'; Пользователь: 'При просмотре фильмов иногда по похожим видео предлагается совершеннно неподходящие фильмы. Так и должно быть?' Ответ: 'рекомендации'; Вопрос: 'Не проходит оплата, банк отклоняет транзакцию'. Ответ: 'оплата'. Вопрос: 'Иногда не открываются фильмы. Помогает только перезагрузка страницы'. Ответ: 'воспроизведение'. Одинарные ковычки лишь разделитель, от тебя требуется ответить лишь классификацией"
    return get_msg_from_llm(SYSTEM_PROMPT + app, prompt)


def main():
    for USER_MSG in USER_MSGS:
        zshot: str = zero_shot(USER_MSG)
        fshot: str = few_shot(USER_MSG)

        print(f"zero shot: {zshot}")
        print(f"few shot:  {fshot}")


if __name__ == "__main__":
    main()
