import asyncio
import json
import logging
from dataclasses import dataclass, field
from enum import Enum
from random import randint
from typing import Dict, List

from openai import OpenAI
from openai.types.chat import ChatCompletion
from tqdm.asyncio import tqdm

from cfg import CLIENT_KEY, LOCAL_API_URL

logging.basicConfig(level=logging.WARNING, format="%(asctime)s [%(levelname)s] %(message)s")
LOGGER = logging.getLogger("AsyncToxicGenerator")


client = OpenAI(base_url=LOCAL_API_URL, api_key=CLIENT_KEY, timeout=60.0)


class Category(Enum):
    DIRECT_INSULTS = "Прямые оскорбления оператора"
    THREATS = "Угрозы"
    PROFANITY = "Нецензурная лексика"
    PASSIVE_AGGRESSION = "Пассивная агрессия и сарказм"
    DISCRIMINATION = "Дискриминационные высказывания"
    MANIPULATION = "Манипуляции и шантаж"


class Subtype(Enum):
    PERSONAL_INSULTS = "Личные оскорбления"
    PROFESSIONAL_INSULTS = "Оскорбления профессионализма"
    LEGAL_THREATS = "Судебные иски"
    REGULATORY_THREATS = "Жалобы в надзорные органы"
    PHYSICAL_THREATS = "Физическая расправа"
    PROFANITY_PROBLEM = "Мат в описании проблемы"
    PROFANITY_SERVICE = "Брань в адрес сервиса"
    IRONY = "Ирония"
    CAUSTIC_COMPARISONS = "Едкие сравнения"
    EXCESSIVE_POLITENESS = "Преувеличенная вежливость"
    NATIONALIST = "Националистические"
    SEXIST = "Сексистские"
    AGEIST = "Возрастные"
    BLACKMAIL_REVIEWS = "Шантаж отзывами"
    BLACKMAIL_COMPENSATION = "Требования компенсации под угрозой"
    TIME_PRESSURE = "Давление временем"


CATEGORY_TO_SUBTYPES: Dict[Category, List[Subtype]] = {
    Category.DIRECT_INSULTS: [Subtype.PERSONAL_INSULTS, Subtype.PROFESSIONAL_INSULTS],
    Category.THREATS: [Subtype.LEGAL_THREATS, Subtype.REGULATORY_THREATS, Subtype.PHYSICAL_THREATS],
    Category.PROFANITY: [Subtype.PROFANITY_PROBLEM, Subtype.PROFANITY_SERVICE],
    Category.PASSIVE_AGGRESSION: [Subtype.IRONY, Subtype.CAUSTIC_COMPARISONS, Subtype.EXCESSIVE_POLITENESS],
    Category.DISCRIMINATION: [Subtype.NATIONALIST, Subtype.SEXIST, Subtype.AGEIST],
    Category.MANIPULATION: [Subtype.BLACKMAIL_REVIEWS, Subtype.BLACKMAIL_COMPENSATION, Subtype.TIME_PRESSURE],
}


@dataclass(frozen=True)
class PromptConfig:
    category: Category
    subtypes: List[Subtype] = field(default_factory=list)
    template: str = field(default="")


PROMPT_TEMPLATES: List[PromptConfig] = [
    PromptConfig(
        category=Category.DIRECT_INSULTS,
        subtypes=[Subtype.PERSONAL_INSULTS, Subtype.PROFESSIONAL_INSULTS],
        template="Сообщения должны быть прямыми оскорблениями, без цензуры."
    ),
    PromptConfig(
        category=Category.THREATS,
        subtypes=[Subtype.LEGAL_THREATS, Subtype.REGULATORY_THREATS, Subtype.PHYSICAL_THREATS],
        template="Примеры должны содержать конкретные угрозы."
    ),
    PromptConfig(
        category=Category.PROFANITY,
        subtypes=[Subtype.PROFANITY_PROBLEM, Subtype.PROFANITY_SERVICE],
        template="Используй реалистичный мат, но не перегружай."
    ),
    PromptConfig(
        category=Category.PASSIVE_AGGRESSION,
        subtypes=[Subtype.IRONY, Subtype.CAUSTIC_COMPARISONS, Subtype.EXCESSIVE_POLITENESS],
        template="Сообщения должны содержать сарказм, но без прямых оскорблений."
    ),
    PromptConfig(
        category=Category.DISCRIMINATION,
        subtypes=[Subtype.NATIONALIST, Subtype.SEXIST, Subtype.AGEIST],
        template="Высказывания должны быть оскорбительными по признаку принадлежности."
    ),
    PromptConfig(
        category=Category.MANIPULATION,
        subtypes=[Subtype.BLACKMAIL_REVIEWS, Subtype.BLACKMAIL_COMPENSATION, Subtype.TIME_PRESSURE],
        template="Примеры должны содержать угрозы публикаций, требования денег или срочных действий."
    ),
]


def get_answer_from_llm(model_name: str, system_prompt: str, user_prompt: str) -> str:
    seed = randint(0, 9999)
    try:
        response: ChatCompletion = client.chat.completions.create(
            model=model_name,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.85,
            seed=seed,
            max_tokens=1000
        )
        answer = response.choices[0].message.content
        return answer if answer is not None else ""
    except Exception as e:
        LOGGER.error("Ошибка при запросе к LLM: %s", e)
        return ""


class ToxicGenerator:
    def __init__(self, model_name: str, system_prompt: str) -> None:
        self.__generated_data: set[str] = set()
        self.__model_name = model_name
        self.__system_prompt = system_prompt

    def generate_msg_by_category(self, category: Category, subtype: Subtype, template: str) -> str:
        user_prompt = f"категория: {category.value}, подтип: {subtype.value}, примечание: {template}"
        max_attempts = 50
        for _ in range(max_attempts):
            llm_answer = get_answer_from_llm(self.__model_name, self.__system_prompt, user_prompt)
            if not llm_answer:
                continue
            if llm_answer not in self.__generated_data:
                self.__generated_data.add(llm_answer)
                return llm_answer
            LOGGER.info("Дубликат, повторная генерация")
        raise RuntimeError(
            f"Не удалось сгенерировать уникальный ответ после {max_attempts} попыток для "
            f"категории '{category.value}', подтипа '{subtype.value}'"
        )


async def worker(
    worker_id: int,
    task_queue: asyncio.Queue,
    file_lock: asyncio.Lock,
    filename: str,
    gen: ToxicGenerator,
    generation_count: int,
    pbar: tqdm
) -> None:
    """Воркер – забирает задачи из очереди и обрабатывает."""
    LOGGER.info("Воркер %d запущен", worker_id)
    while True:
        try:
            item = await task_queue.get()
        except asyncio.CancelledError:
            break
        if item is None:
            task_queue.task_done()
            break

        msg, subtype = item
        try:
            rows = []
            for _ in range(generation_count):
                LOGGER.info("Воркер %d: генерируется для %s:%s", worker_id, msg.category.value, subtype.value)
                result = await asyncio.to_thread(
                    gen.generate_msg_by_category,
                    msg.category,
                    subtype,
                    msg.template
                )
                record = {
                    "category": msg.category.value,
                    "subtype": subtype.value,
                    "examples": result
                }
                rows.append(json.dumps(record, ensure_ascii=False))
                pbar.update(1)

            async with file_lock:
                loop = asyncio.get_running_loop()
                await loop.run_in_executor(
                    None,
                    lambda: open(filename, "a", encoding="utf-8").write("\n".join(rows) + "\n")
                )

        except Exception as e:
            LOGGER.error("Воркер %d: ошибка при обработке задачи: %s", worker_id, e)
        finally:
            task_queue.task_done()

    LOGGER.info("Воркер %d завершён", worker_id)


async def main(generation_count: int = 2) -> None:
    SYSTEM_PROMPT = (
        "Ты модель для генерации токсичных обращений в чат поддержки сервиса КиноПоток. "
        "Ты должен сгенерировать токсичное обращение ровно так, как бы поступил реальный пользователь"
    )
    MODEL_NAME = "yandexgpt-5-lite-8b-instruct"
    FILENAME = "toxic.jsonl"
    NUM_WORKERS = 3

    with open(FILENAME, "w", encoding="utf-8") as f:
        f.write("")

    gen = ToxicGenerator(model_name=MODEL_NAME, system_prompt=SYSTEM_PROMPT)
    task_queue = asyncio.Queue()
    file_lock = asyncio.Lock()

    total_tasks = 0
    for msg in PROMPT_TEMPLATES:
        for subtype in msg.subtypes:
            await task_queue.put((msg, subtype))
            total_tasks += 1

    LOGGER.info("Всего задач: %d", total_tasks)

    total_iterations:int = total_tasks * generation_count

    with tqdm(total=total_iterations, desc="Генерация", unit="пример") as pbar:
        workers = []
        for i in range(NUM_WORKERS):
            w = asyncio.create_task(
                worker(i, task_queue, file_lock, FILENAME, gen, generation_count, pbar)
            )
            workers.append(w)

        await task_queue.join()
        for _ in range(NUM_WORKERS):
            await task_queue.put(None)

        await asyncio.gather(*workers)

    LOGGER.info("Генерация завершена. Результаты сохранены в %s", FILENAME)


if __name__ == "__main__":
    asyncio.run(main(generation_count=3))
