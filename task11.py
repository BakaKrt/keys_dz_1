from datetime import date

from openai import OpenAI

from task5 import create_chat_completion
from cfg import LOCAL_API_URL, CLIENT_KEY

SYSTEM_PROMPT = ""
USER_PROMPT = "Какие фильмы выходят в кинотеатрах на этой неделе? Ответь кратко."
MODEL_NAME = "yandexgpt-5-lite-8b-instruct"

client = OpenAI(base_url=LOCAL_API_URL, api_key=CLIENT_KEY)

answer1: str = create_chat_completion(client, system_prompt=SYSTEM_PROMPT, model_name=MODEL_NAME, user_prompt=USER_PROMPT)

SYSTEM_PROMPT = f"Текущая дата: {date.today()}"
answer2: str = create_chat_completion(client, system_prompt=SYSTEM_PROMPT, model_name=MODEL_NAME, user_prompt=USER_PROMPT)

print(f"ответ 1: {answer1}")
print(f"ответ 2: {answer2}")

print(f"ответы одинаковы? {answer1 == answer2}")
