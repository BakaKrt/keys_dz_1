import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import time

MODEL_NAMES = [
    "Qwen/Qwen3.5-4B",           # проверьте актуальное имя
    "google/gemma-2-4b-it",      # актуальное имя
    "Vikhrmodels/QVikhr-3-4B-Instruction"
]

USER_PROMPT = "Пользователь спрашивает: как отменить автопродление подписки в мобильном приложении на iOS? Составь пошаговую инструкцию."

DEVICE = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
print(f"--- Использование устройства: {DEVICE} ---\n")

for MODEL_NAME in MODEL_NAMES:
    start_time = time.time()
    print(f"=== Запуск модели {MODEL_NAME} на устройстве {DEVICE} ===")

    # Исправлено: убрали .to(DEVICE) у токенизатора
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)

    # Для некоторых моделей нужно установить pad_token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.bfloat16,  # при необходимости заменить на float16
        device_map="auto"            # автоматическое распределение
    ).to(DEVICE)

    # Используем шаблон чата (если модель его поддерживает)
    messages = [{"role": "user", "content": USER_PROMPT}]
    # ... загрузка токенизатора и модели ...

    inputs = tokenizer(USER_PROMPT, return_tensors="pt", padding=True, truncation=True).to(DEVICE)

    input_tokens_count = inputs['input_ids'].shape[1]   # или len(inputs['input_ids'][0])

    with torch.no_grad():
        outputs = model.generate(
            **inputs,                          # <-- РАСПАКОВКА
            max_new_tokens=800,
            do_sample=True,
            temperature=0.7,
            pad_token_id=tokenizer.eos_token_id
        )

    generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    elapsed_time = time.time() - start_time

    total_tokens = outputs.shape[1]                     # длина всей последовательности
    generated_tokens_count = total_tokens - input_tokens_count

    print("\n==============================")
    print(f"Время выполнения: {elapsed_time:.2f} секунд")
    print("--- ВВОД (Prompt) ---")
    print(USER_PROMPT)
    print("\n=== ГЕНЕРИРУЕМЫЙ ОТВЕТ ===")
    print(generated_text)
    print(f"Количество входных токенов: {input_tokens_count}, выходных: {generated_tokens_count}")

    # Очистка памяти перед следующей моделью
    del model
    torch.cuda.empty_cache()
