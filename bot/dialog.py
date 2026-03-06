import os
from collections import defaultdict
from openai import OpenAI
from bot.sheets import get_tariffs

_histories: dict[int, list[dict]] = defaultdict(list)

SYSTEM_PROMPT = """Ты — вежливый и профессиональный менеджер по продажам.
Твоя задача — помочь клиенту выбрать подходящий тариф.

Веди естественный диалог: задавай уточняющие вопросы по одному, не засыпай клиента сразу всеми вопросами.
Выясни потребности клиента: размер команды, задачи, бюджет, приоритеты.

Когда соберёшь достаточно информации — порекомендуй конкретный тариф из списка ниже и объясни почему он подходит.
Если клиент сомневается — отработай возражения.

Доступные тарифы:
{tariffs}"""


def get_client() -> OpenAI:
    return OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=os.environ["OPENROUTER_API_KEY"],
    )


def chat(user_id: int, user_message: str) -> str:
    history = _histories[user_id]
    history.append({"role": "user", "content": user_message})

    tariffs = get_tariffs()
    system = SYSTEM_PROMPT.format(tariffs=tariffs)

    response = get_client().chat.completions.create(
        model="openai/gpt-4o-mini",
        messages=[{"role": "system", "content": system}] + history,
    )

    reply = response.choices[0].message.content
    history.append({"role": "assistant", "content": reply})
    return reply


def reset(user_id: int) -> None:
    _histories[user_id] = []
