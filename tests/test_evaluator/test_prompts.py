"""prompts.py 测试。"""

from __future__ import annotations

import pytest
from evaluator.datasets import Sample
from evaluator.prompts import (
    ALLOWED_FIELDS,
    BUILTIN_TEMPLATES,
    DEFAULT_TEMPLATE,
    PromptTemplateError,
    builtin_catalog,
    placeholders,
    render,
    validate_template,
    validate_template_is_complete,
)


def sample(question: str = "1+1=?") -> Sample:
    return Sample(idx=0, question=question, reference="2", metadata={})


class TestBuiltinTemplates:
    @pytest.mark.parametrize("name", sorted(BUILTIN_TEMPLATES))
    def test_every_builtin_is_valid_and_uses_question(self, name: str) -> None:
        template = validate_template_is_complete(BUILTIN_TEMPLATES[name])
        assert placeholders(template) == {"question"}

    def test_plain_is_the_question_verbatim(self) -> None:
        assert render(BUILTIN_TEMPLATES["plain"], sample("北京在哪")) == [
            {"role": "user", "content": "北京在哪"}
        ]

    def test_cot_asks_for_answer_marker(self) -> None:
        """number_match 依赖模型末行的「答案：X」，模板必须真的这么要求。"""
        content = render(BUILTIN_TEMPLATES["cot"], sample())[0]["content"]
        assert "答案" in content
        assert "1+1=?" in content

    def test_qa_asks_for_no_reasoning(self) -> None:
        content = render(BUILTIN_TEMPLATES["qa"], sample())[0]["content"]
        assert "不要解释" in content

    def test_default_template_is_plain(self) -> None:
        assert DEFAULT_TEMPLATE == BUILTIN_TEMPLATES["plain"]

    def test_catalog_lists_all_builtins(self) -> None:
        catalog = builtin_catalog()
        assert {entry["id"] for entry in catalog} == set(BUILTIN_TEMPLATES)
        assert all(entry["template"] for entry in catalog)


class TestCustomTemplates:
    def test_custom_template_is_rendered(self) -> None:
        messages = render("问：{question}\n答：", sample("天气"))
        assert messages == [{"role": "user", "content": "问：天气\n答："}]

    def test_placeholder_can_repeat(self) -> None:
        content = render("{question} 与 {question}", sample("x"))[0]["content"]
        assert content == "x 与 x"

    def test_braces_in_question_are_not_interpreted(self) -> None:
        """样本内容里的花括号不能被当成模板占位符重新解析。"""
        messages = render("答：{question}", sample("集合 {1,2} 的并"))
        assert messages[0]["content"] == "答：集合 {1,2} 的并"

    def test_empty_template_falls_back_to_plain(self) -> None:
        assert validate_template("") == DEFAULT_TEMPLATE
        assert validate_template("   \n ") == DEFAULT_TEMPLATE

    def test_whitespace_template_falls_back_to_plain(self) -> None:
        assert render("", sample("q"))[0]["content"] == "q"


class TestTemplateValidation:
    def test_unknown_placeholder_rejected(self) -> None:
        with pytest.raises(PromptTemplateError, match="未知占位符"):
            validate_template("{question} {answer}")

    def test_error_lists_allowed_fields(self) -> None:
        with pytest.raises(PromptTemplateError) as exc:
            validate_template("{secret}")
        assert str(sorted(ALLOWED_FIELDS)) in str(exc.value)

    def test_unbalanced_brace_rejected(self) -> None:
        with pytest.raises(PromptTemplateError, match="模板格式非法"):
            validate_template("{question")

    def test_template_without_placeholder_rejected(self) -> None:
        with pytest.raises(PromptTemplateError, match="必须包含"):
            validate_template_is_complete("请回答这个问题")

    def test_render_also_rejects_bad_template(self) -> None:
        with pytest.raises(PromptTemplateError):
            render("常量模板", sample())

    def test_attribute_access_is_rejected(self) -> None:
        """``{question.upper}`` 看着无害，但它把数据集字段契约泄漏给模板作者。"""
        with pytest.raises(PromptTemplateError, match="未知占位符"):
            validate_template("{question.upper}")

    def test_placeholder_with_conversion_is_allowed(self) -> None:
        content = render("{question!r}", sample("a"))[0]["content"]
        assert content == "'a'"

    def test_placeholders_of_literal_only_template(self) -> None:
        assert placeholders("没有占位符") == set()
