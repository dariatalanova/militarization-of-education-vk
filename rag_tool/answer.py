"""Ответ на качественный вопрос по найденным постам: языковая модель пишет короткий ответ только по ним и после
каждого утверждения ставит номера постов в скобках ([2], [1, 4]); если посты не отвечают на вопрос, она так и
говорит (отказ). Посты нумеруются в порядке выдачи (text_search/retrieve.py), их тексты обрезаются до POST_CHARS
знаков: в Space у модели контекст 4096 токенов.

Ссылки проверяются (Citations): номера вне списка постов считаются неверными и пишутся в лог — по ним потом
считается точность ссылок (раздел «Answer generation» в rag_tool/README.md).

    python rag_tool/answer.py "Что школьники пишут в письмах солдатам?"   # нужны Ollama и база
"""
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import llm  # noqa: E402

# сколько постов получает модель и сколько знаков каждого: 20 постов по 350 знаков (~3 000 токенов, ~45 с в Space) —
# столько же, сколько в списке, и как в плане эксперимента 2 (15–20 постов); было 8 по 600 (2 200 токенов, ~36 с) —
# ответ опирался на слишком мало постов. В контекст 4096 токенов входят промпт и ответ (до 400 токенов)
# Через API (llm.REMOTE: Qwen3-235B, контекст 262 тыс. токенов) — 1 500 знаков: почти весь пост (~12 тыс. токенов
# на 20 постов, ~0,1 цента за ответ)
POSTS = 20
POST_CHARS = 1500 if llm.REMOTE else 350

SYSTEM = """You help researchers and journalists who study how Russian schools, kindergartens, colleges and \
universities take part in war-related activities (the war in Ukraine). You get a question and numbered VK posts of \
these institutions. Answer the question using only these posts.

- Write 3–6 sentences in the language of the question. Summarise what the posts show (what was done, how, by whom): \
group them by the kinds of activities and name each kind with a concrete detail; do not list the posts one by one.
- Every sentence ends with the numbers of the posts that show it most clearly, in square brackets, at most 3: [2] or \
[1, 4, 7]. Never list all posts or long ranges of numbers. Leave out what no post shows concretely.
- Use only facts from the posts. If the posts do not answer the question, write one sentence saying that the found \
posts do not answer it, and nothing else.
- Do not name individual people: write "a teacher", "pupils", "a war participant".
- Use a neutral tone. When you repeat the posts' own terms (СВО, "героев", "защитников Отечества"), put them in \
quotes; do not take them over as your own words."""


@dataclass
class Answer:
    text: str
    cited: list = field(default_factory=list)    # номера постов, на которые есть ссылки (1…n)
    invalid: list = field(default_factory=list)  # номера вне списка постов
    seconds: float = 0.0


def PostsBlock(posts):
    lines = []
    for i, post in enumerate(posts.head(POSTS).itertuples(), 1):
        text = ' '.join(str(post.post_text or '').split())
        if len(text) > POST_CHARS:
            text = text[:POST_CHARS].rsplit(' ', 1)[0] + ' …'
        lines.append(f'[{i}] {post.post_date} · {post.institution_type} · {post.region or "region unknown"}\n{text}')
    return '\n\n'.join(lines)


MAX_CITED = 3  # номеров в одних скобках


def Trim(text):
    """Скобки с длинным списком номеров ([1, 2, … 20]) -> первые MAX_CITED номеров (посты ближе к вопросу идут
    раньше). Модель 4B по одному правилу промпта так не делает: с 20 постами она ставила после общего утверждения
    все номера. Возвращает (текст, сколько скобок обрезано)."""
    trimmed = 0

    def Cut(match):
        nonlocal trimmed
        numbers = list(dict.fromkeys(re.findall(r'\d+', match.group(1))))
        if len(numbers) <= MAX_CITED:
            return match.group(0)
        trimmed += 1
        return '[' + ', '.join(numbers[:MAX_CITED]) + ']'
    return re.sub(r'\[([\d,\s]+)\]', Cut, text), trimmed


def Citations(text, n):
    numbers = [int(x) for group in re.findall(r'\[([\d,\s]+)\]', text) for x in re.findall(r'\d+', group)]
    return sorted({k for k in numbers if 1 <= k <= n}), sorted({k for k in numbers if not 1 <= k <= n})


def Generate(question, posts):
    """Вопрос и найденные посты (DataFrame retrieve.SearchPosts) -> Answer."""
    messages = [{'role': 'system', 'content': SYSTEM},
                {'role': 'user', 'content': f'Question: {question}\n\nPosts:\n\n{PostsBlock(posts)}'}]
    text, stats = llm.Chat(messages, num_predict=400)
    text = text.strip()
    cited, invalid = Citations(text, min(POSTS, len(posts)))
    if not cited and len(text) > 200:
        # ответ без единой ссылки (не отказ: отказ — одно предложение): модель с 20 постами так однажды ответила —
        # один повтор с напоминанием; промпт тот же, поэтому из кэша Ollama считается только ответ
        messages += [{'role': 'assistant', 'content': text},
                     {'role': 'user', 'content': 'Rewrite the answer: end every sentence with the numbers of the posts '
                                                 'it is based on in square brackets, at most 3, e.g. [2] or [1, 4].'}]
        retry, more = llm.Chat(messages, num_predict=400)
        stats = {k: round(stats[k] + more[k], 6) for k in stats}
        retry_cited, retry_invalid = Citations(retry.strip(), min(POSTS, len(posts)))
        if retry_cited:
            text, cited, invalid = retry.strip(), retry_cited, retry_invalid
        stats['retried'] = True
    # неверные номера — по ответу модели до обрезки (для точности ссылок), отмеченные в списке — после
    _, invalid = Citations(text, min(POSTS, len(posts)))
    text, stats['trimmed'] = Trim(text)
    cited, _ = Citations(text, min(POSTS, len(posts)))
    print('answer', {'posts': min(POSTS, len(posts)), 'cited': cited, 'invalid': invalid, **stats}, flush=True)
    return Answer(text=text, cited=cited, invalid=invalid, seconds=stats['seconds'])


if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parent / 'text_search'))
    from retrieve import SearchPosts
    for q in sys.argv[1:]:
        found = SearchPosts(q, limit=POSTS)
        a = Generate(q, found)
        print(f'\n{q}  ({a.seconds} с)\n{a.text}\nссылки: {a.cited}, неверные: {a.invalid}')
