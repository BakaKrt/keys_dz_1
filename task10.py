import json
from openai import OpenAI
from cfg import CLIENT_KEY, LOCAL_API_URL

client = OpenAI(base_url=LOCAL_API_URL, api_key=CLIENT_KEY)
MODEL_NAME = "qwen/qwen3.5-2b"

tools = [{
    "type": "function",
    "function": {
        "name": "check_subscription_status",
        "description": "Получить информацию о подписке по ID пользователя",
        "parameters": {
            "type": "object",
            "properties": {
                "user_id": {"type": "string", "description": "Идентификатор пользователя"}
            },
            "required": ["user_id"]
        }
    }
}]


def check_subscription_status(user_id: str) -> str:
    """Симуляция проверки подписки. Возвращает JSON с данными."""
    data = {
        "subscription_type": "Стандарт",
        "expires": "2025-06-15",
        "payment_status": "active",
        "auto_renewal": True
    }
    return json.dumps(data, ensure_ascii=False)


def main() -> None:
    messages = [{"role": "user", "content": "Проверь мою подписку, мой ID - user_38291"}]

    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=messages,
        tools=tools,
        tool_choice="auto"
    )

    msg = response.choices[0].message

    if msg.tool_calls:
        call = msg.tool_calls[0]
        if call.function.name == "check_subscription_status":
            args = json.loads(call.function.arguments)
            result_json = check_subscription_status(**args)

            messages.append(msg)
            messages.append({
                "role": "tool",
                "tool_call_id": call.id,
                "content": result_json
            })

            final = client.chat.completions.create(
                model=MODEL_NAME,
                messages=messages,
                tools=tools
            )
            print("Финальный ответ модели:")
            print(final.choices[0].message.content)
        else:
            print(f"Вызван неизвестный инструмент: {call.function.name}")
    else:
        print("Модель не вызвала инструмент, вот её текстовый ответ:")
        print(msg.content)

if __name__ == "__main__":
    main()
