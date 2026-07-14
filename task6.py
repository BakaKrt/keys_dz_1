from openai import OpenAI

from task5 import create_chat_completion
from cfg import LOCAL_API_URL, CLIENT_KEY

PROMPT = "Объясни разницу между тарифами Базовый и премиум в онлайн-кинотеатре"
MODEL_NAME = "qwen/qwen2.5-vl-3b"
client = OpenAI(base_url=LOCAL_API_URL, api_key=CLIENT_KEY)

answer1: str = create_chat_completion(client, PROMPT, MODEL_NAME, temperature=0)
answer2: str = create_chat_completion(client, PROMPT, MODEL_NAME, temperature=0)

if answer1 != answer2:
    print("ответы не одинаковы")
else:
    print("ответы одинаковы")

print(answer1, answer2)
