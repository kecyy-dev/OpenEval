"""选项集（``choices``）与正确项索引（``gold``）的推导。

分类任务的评测正确性完全取决于这两列，而源数据往往**没有**它们：
MapFinBen 的 train 集只有 ``conversations`` + ``label``，选项集只存在于
valid/test。三条推导策略按优先级排列：

``harvest``
    从**已经带 ``choices``** 的参考 split 里，按「指令前缀」采集
    ``前缀 → 选项集`` 映射，再套用到待转换的数据。同一个数据集里同一段指令
    对应的选项集是固定的，因此前缀足够当键。
``vocab``
    显式词表，``{"前缀或 *": ["选项", ...]}``。用来补 ``harvest`` 的缺口。
``letters``
    从 ``text`` 里的选项标记数推出 ``A`` ~ ``N``。只适用于选项就是字母序的
    选择题（MapFinAS 的题量在 2~6 之间浮动）。

三条都拿不到就**不猜**：该样本按无选项处理并计数。猜错的选项集会让
weighted-F1 / MCC 变成一组看起来正常、实则毫无意义的数字。
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from ..datasets import DatasetError

#: 「指令前缀」在 ``query`` 里最多取多少字符。取文本出现位置之前的内容；
#: 找不到就退化成开头固定长度 —— 后者对指令措辞多变的数据集仍能起区分作用。
PREFIX_FALLBACK_CHARS = 120

#: 选项标记形如 ``A:`` / ``B.`` / ``C)`` / ``D、``。三种约束缺一不可：
#:
#: - 只认大写 —— 正文里小写的 ``s.``、``a:`` 俯拾皆是
#: - 左侧不能紧贴字母数字 —— 否则 ``AO:`` 里的 ``O`` 会被当成选项
#: - 右侧必须紧跟分隔符 —— 否则 ``Answer:`` 里的 ``A`` 会被当成选项
#:
#: 同时匹配希腊字母：MapFinBen 的希腊语选择题用希腊字母当选项标签。
_MARKER_RE = re.compile(r"(?<![A-Za-z0-9])[\"“”']?([A-ZΑ-Ω])[\"“”']?\s*[:：)、、.]")

#: 希腊大写字母表。选项标签写成希腊字母时，第 i 个选项既可能是拉丁
#: ``chr(ord('A') + i)`` 也可能是希腊表的第 i 个字母 —— 按**序号**而不是读音
#: 来认，读音映射既不完整也会把 Θ 硬塞成某个不相干的拉丁字母。
GREEK_UPPERCASE: str = "ΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡΣΤΥΦΧΨΩ"

#: 至少要有两个选项才算识别成功。只认出一个 ``A`` 的多半是把正文里的缩写
#: （``S.A. de C.V.``）当成了选项，而单项选择的分类任务本身没有意义。
MIN_LETTER_CHOICES = 2


class ChoicesError(DatasetError):
    """选项集推导失败。"""


class ChoicesStrategy(StrEnum):
    """选项集推导策略。"""

    HARVEST = "harvest"
    VOCAB = "vocab"
    LETTERS = "letters"
    NONE = "none"


@dataclass(frozen=True)
class ChoicesResult:
    """一条样本的推导结果。``strategy`` 是实际生效的那条，``None`` 表示没推出来。"""

    choices: tuple[str, ...] | None
    gold: int | None
    strategy: ChoicesStrategy | None
    #: ``answer`` 不在 ``choices`` 里 —— 选项集与标注自相矛盾，交报告不猜。
    answer_outside_choices: bool = False


@dataclass
class ChoicesStats:
    """推导过程的计数，全部进校验报告。

    可变：这是 :func:`~evaluator.normalize.build.normalize` 的累加器，
    跑完再随报告一起冻结成不可变的 JSON。
    """

    covered: int = 0
    uncovered: int = 0
    by_strategy: dict[str, int] = field(default_factory=dict)
    gold_recomputed: int = 0
    gold_mismatch: int = 0
    answer_outside_choices: int = 0
    duplicate_ids: int = 0

    def to_json(self) -> dict[str, Any]:
        return {
            "covered": self.covered,
            "uncovered": self.uncovered,
            "by_strategy": dict(self.by_strategy),
            "gold_recomputed": self.gold_recomputed,
            "gold_mismatch": self.gold_mismatch,
            "answer_outside_choices": self.answer_outside_choices,
            "duplicate_ids": self.duplicate_ids,
        }


def instruction_prefix(query: str, text: str) -> str:
    """取指令前缀 —— MapFinBen 里 ``query`` = 指令 + 输入文本。

    有 ``text`` 时以它在 ``query`` 中的位置为界，指令就是它之前的部分；
    没有或找不到就退化成开头固定长度。
    """
    if text:
        position = query.find(text)
        if position > 0:
            return query[:position]
    return query[:PREFIX_FALLBACK_CHARS]


def normalize_letter(raw: str) -> str:
    """把希腊字母折叠成同位置的拉丁字母；其余原样返回。

    「同位置」指希腊字母表里的序号：``Ε``（Epsilon，第 5 个）→ ``E``。
    第 25 个及以后（希腊语的双字母编号，如 ``ΣΤ`` 表示 26）没有对应的
    单字母，原样返回，由 :func:`letter_choices` 的连续性检查去发现缺口。
    """
    index = GREEK_UPPERCASE.find(raw)
    if 0 <= index < 26:
        return chr(ord("A") + index)
    return raw


def letter_choices(text: str) -> tuple[str, ...]:
    """从文本里的选项标记推出 ``A`` ~ ``N``。

    直接取全部标记会把 ``Q:``（题干标记）也算进去，因此从第一个 ``A`` 开始、
    只沿着「下一个字母确实在后面出现过」的连续序列走，遇到缺口即停。序号 i
    同时接受拉丁 ``A+i`` 与希腊字母表第 i 个字母（见 :func:`normalize_letter`），
    返回值一律是拉丁字母 —— 这是**有意的归一**：MapFinAS 里有一批样本把第 5 个
    选项写成希腊 Epsilon，模型输出的是拉丁 ``E``，不归一会让子串匹配失效。

    刻意**不**对标记去重：正文里常有 ``C.V.`` 之类的缩写，早于真正的选项出现。
    一旦按字母去重，那个先到的 ``C`` 会把后面真正的选项 ``C`` 顶掉，序列就
    在 ``B`` 处断了。

    少于两个字母时返回空 —— 那是把缩写误认成选项，不是真的只有一个选项。
    """
    positions: list[tuple[int, str]] = [
        (match.start(), normalize_letter(match.group(1)))
        for match in _MARKER_RE.finditer(text)
    ]
    if not positions:
        return ()

    start = next((pos for pos, letter in positions if letter == "A"), None)
    if start is None:
        return ()

    letters: list[str] = []
    index = 0
    while True:
        expected = chr(ord("A") + index)
        if index >= len(GREEK_UPPERCASE):
            break
        greek = GREEK_UPPERCASE[index]
        if not any(
            pos >= start and letter in (expected, greek) for pos, letter in positions
        ):
            break
        letters.append(expected)
        index += 1
    if len(letters) < MIN_LETTER_CHOICES:
        return ()
    return tuple(letters)


@dataclass
class ChoicesResolver:
    """按「指令前缀」索引的选项集解析器。

    ``table`` 是从参考记录统计出来的前缀表，``overrides`` 与 ``fallback`` 是
    人工给定的词表。三个来源分开存而不是合并成一个字典 —— 报告要按来源分别
    计数，「采集到的」与「人给的」混成一堆就分不清了。

    优先级：人工词表 > 统计词表 > 字母推断。
    """

    table: dict[str, tuple[str, ...]] = field(default_factory=dict)
    overrides: dict[str, tuple[str, ...]] = field(default_factory=dict)
    fallback: tuple[str, ...] | None = None
    use_letters: bool = False
    #: 建表时出现前缀冲突的记录，用于报告。冲突前缀不进表。
    conflicts: list[dict[str, Any]] = field(default_factory=list)
    #: 参考数据里出现过的前缀总数（含被冲突排除掉的）。
    reference_prefixes: int = 0

    @property
    def prefix_count(self) -> int:
        return len(self.table) + len(self.overrides)

    def resolve(self, query: str, text: str, answer: str) -> ChoicesResult:
        """推导一条样本的选项集与 ``gold``。

        选项可能只出现在 ``query`` 里（query = 指令 + 选项 + 文本），也可能只在
        ``text`` 里，两个位置都试。
        """
        prefix = instruction_prefix(query, text)
        attempts: list[tuple[ChoicesStrategy, tuple[str, ...] | None]] = [
            (ChoicesStrategy.VOCAB, self.overrides.get(prefix)),
            (ChoicesStrategy.HARVEST, self.table.get(prefix)),
            (ChoicesStrategy.VOCAB, self.fallback),
        ]
        if self.use_letters:
            attempts.append((ChoicesStrategy.LETTERS, letter_choices(query) or None))
            if text and text != query:
                attempts.append((ChoicesStrategy.LETTERS, letter_choices(text) or None))

        for strategy, choices in attempts:
            if not choices:
                continue
            gold, outside = find_gold(choices, answer)
            return ChoicesResult(
                choices=choices,
                gold=gold,
                strategy=strategy,
                answer_outside_choices=outside,
            )
        return ChoicesResult(choices=None, gold=None, strategy=None)


def find_gold(choices: tuple[str, ...], answer: str) -> tuple[int | None, bool]:
    """在选项集里定位正确项。

    先精确匹配，再退回忽略大小写 —— MapFinBen 的判定逻辑
    （``tasks/mapfin.py`` 的 ``process_results``）会把选项与预测一并小写，
    所以只有大小写不同的两个选项对它来说是歧义的，这种数据我们照样能算。
    两者都不中时返回 ``(None, True)``，由报告如实记下。
    """
    if answer in choices:
        return choices.index(answer), False
    folded = answer.casefold()
    matches = [i for i, choice in enumerate(choices) if choice.casefold() == folded]
    if len(matches) == 1:
        return matches[0], False
    return None, True


def harvest_table(
    records: list[tuple[str, str, tuple[str, ...]]],
) -> tuple[dict[str, tuple[str, ...]], list[dict[str, Any]], int]:
    """从参考记录建 ``前缀 → 选项集`` 表。

    ``records`` 是 ``(query, text, choices)`` 三元组。

    **同一前缀给出多个不同选项集时，该前缀不进表。** 这不是可以靠投票解决的
    情况 —— 前缀此时根本不是有效的键。实测 MapFinAS 里有一段希腊语指令同时
    对应 2 / 4 / 5 / 8 个选项的题目共 285 条；取众数会让其中 47 条拿到错误的
    选项集，而把整个前缀排除掉、改由 :func:`letter_choices` 逐条从题面推断，
    错的数量降到 8 条。前缀冲突原样记进返回值，由报告点名。
    """
    grouped: dict[str, Counter[tuple[str, ...]]] = {}
    for query, text, choices in records:
        prefix = instruction_prefix(query, text)
        grouped.setdefault(prefix, Counter())[tuple(choices)] += 1

    table: dict[str, tuple[str, ...]] = {}
    conflicts: list[dict[str, Any]] = []
    for prefix, counter in grouped.items():
        if len(counter) > 1:
            conflicts.append(
                {
                    "prefix": prefix,
                    "variants": [
                        {"choices": list(key), "count": count}
                        for key, count in counter.most_common()
                    ],
                }
            )
            continue
        table[prefix] = next(iter(counter))
    return table, conflicts, len(grouped)


def build_resolver(
    *,
    harvest_from: list[tuple[str, str, tuple[str, ...]]] | None = None,
    vocab: dict[str, tuple[str, ...]] | None = None,
    letters: bool = False,
) -> ChoicesResolver:
    """组装解析器。``vocab`` 的 ``"*"`` 单独存为通配兜底。"""
    resolver = ChoicesResolver(use_letters=letters)
    if harvest_from:
        table, conflicts, count = harvest_table(harvest_from)
        resolver.table.update(table)
        resolver.conflicts = conflicts
        resolver.reference_prefixes = count
    if vocab:
        for prefix, values in vocab.items():
            if prefix == "*":
                resolver.fallback = values
            else:
                resolver.overrides[prefix] = values
    return resolver


def load_vocab(payload: Any, *, origin: str) -> dict[str, tuple[str, ...]]:
    """解析词表文件。

    接受 ``{"前缀": ["a", "b"]}`` 或 ``{"前缀": "a,b"}`` 两种写法 —— 前者
    适配本来就存成列表的标注文件，后者适配从表格里导出的字符串。
    """
    if not isinstance(payload, dict):
        raise ChoicesError(f"{origin}：词表顶层必须是对象，实际是 {type(payload).__name__}")
    table: dict[str, tuple[str, ...]] = {}
    for prefix, raw in payload.items():
        if isinstance(raw, str):
            values = tuple(part.strip() for part in raw.split(",") if part.strip())
        elif isinstance(raw, list) and all(isinstance(item, str) for item in raw):
            values = tuple(item.strip() for item in raw if item.strip())
        else:
            raise ChoicesError(f"{origin}：键 {prefix!r} 的值必须是字符串数组或逗号分隔字符串")
        if not values:
            raise ChoicesError(f"{origin}：键 {prefix!r} 的选项集为空")
        table[str(prefix)] = values
    if not table:
        raise ChoicesError(f"{origin}：词表为空")
    return table


__all__ = [
    "GREEK_UPPERCASE",
    "MIN_LETTER_CHOICES",
    "PREFIX_FALLBACK_CHARS",
    "ChoicesError",
    "ChoicesResolver",
    "ChoicesResult",
    "ChoicesStats",
    "ChoicesStrategy",
    "build_resolver",
    "find_gold",
    "harvest_table",
    "instruction_prefix",
    "letter_choices",
    "load_vocab",
    "normalize_letter",
]
