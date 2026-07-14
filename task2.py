from transformers import AutoTokenizer


class Tokens:
    def __init__(self, model_name: str, cost: int, tokens: list[str]):
        self.model_name: str = model_name
        self.cost: int = cost
        self.text: list[str] = tokens
        self.tokens_count: int = len(self.text)


# Исходный текст
text = "Здравствуйте, у меня не работает воспроизведение фильма на телевизоре Samsung. Подписка оплачена, но при нажатии на кнопку Play экран остается черным. Перезагрузка приложения не помогла. Что делать?"

# https://aistudio.yandex.ru/docs/ru/ai-studio/pricing.html?tabs=defaultTabsGroup-1qipgxi8_rutube
sad: list[Tokens] = [
    Tokens("Qwen/Qwen2.5-7B-Instruct", 100, []),
    Tokens("yandex/YandexGPT-5-Lite-8B-instruct", 200, []),
]


def get_tokens(model_name: str, cost: int, text: str) -> Tokens | None:
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        encoded_ids = tokenizer.encode(text, add_special_tokens=False)
        tokens_str: list[str] = [tokenizer.decode([tid]) for tid in encoded_ids]

        return Tokens(model_name, cost, tokens_str)

    except Exception as e:
        print(f"КРИТИЧЕСКАЯ ОШИБКА для {model_name}: {e}")
        return None


def main():
    all_tokens: list[Tokens] = []
    for info in sad:
        print(f"анализ модели {info.model_name}")
        tokens = get_tokens(info.model_name, info.cost, text)
        if tokens is None:
            print("ошибка при анализе модели")
            return

        print("полученные токены:")
        print(tokens.text, sep=" | ")

        all_tokens.append(tokens)

    for tokens in all_tokens:
        print(
            f"{tokens.model_name}: {tokens.tokens_count} токенов\t за цену 1млн токенов: {tokens.cost}"
        )


if __name__ == "__main__":
    main()
