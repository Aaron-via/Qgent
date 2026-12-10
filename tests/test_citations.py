import chat_agent as ca


def _index():
    titles = {
        "4.1 classification accuracy": "4.1 Classification Accuracy",
        "4.2 robustness to image corruptions and reduced training data": (
            "4.2 Robustness to Image Corruptions and Reduced Training Data"
        ),
        "4.4 transfer learning": "4.4 Transfer Learning",
    }
    paths = {
        f"section: {section}, block index: {block}"
        for section, block in (
            ("4.1 classification accuracy", 1),
            ("4.1 classification accuracy", 2),
            ("4.2 robustness to image corruptions and reduced training data", 1),
            ("4.4 transfer learning", 1),
        )
    }
    return {9: (paths, set(titles), titles)}


def _tool(*, multi=False, paper_id=9):
    tool = ca.ToolBox.__new__(ca.ToolBox)
    tool.paper_id = paper_id
    tool.user_id = 1
    tool.multi = multi
    tool._evidence = _index()
    tool._library = {9: "Supervised Contrastive Learning"}
    return tool


def test_valid_citation_is_rewritten_to_the_stored_title():
    tool = _tool()
    answer = (
        "结果如下。"
        "[来源: execute_sql, Section: 4.1 Classification Accuracy, Block Index: 1]"
    )

    rewritten, bad = tool.normalise_citations(answer)

    assert bad == []
    assert "execute_sql" not in rewritten
    assert (
        "[来源: Section: 4.1 Classification Accuracy, Block Index: 1]"
        in rewritten
    )


def test_section_prefix_is_expanded_to_the_canonical_title():
    tool = _tool()

    rewritten, bad = tool.normalise_citations("[来源: Section: 4.1 Classification]")

    assert bad == []
    assert "[来源: Section: 4.1 Classification Accuracy]" in rewritten


def test_invented_citation_is_demoted_and_reported():
    tool = _tool()
    answer = (
        "结果如下。"
        "[来源: Section: 4.1 Image Classification, Block Index: 1]"
    )

    rewritten, bad = tool.normalise_citations(answer)

    assert bad == ["Section: 4.1 Image Classification, Block Index: 1"]
    # No longer matches the frontend's `[来源:` badge pattern.
    assert "[来源: " not in rewritten
    assert (
        "[来源校验失败: Section: 4.1 Image Classification, Block Index: 1]"
        in rewritten
    )


def test_multi_mode_uses_the_catalogue_title_and_id():
    tool = _tool(multi=True, paper_id=None)
    answer = (
        "[来源: 《Wrong Title》, paper_id: 9, "
        "Section: 4.1 Classification Accuracy, Block Index: 1]"
    )

    rewritten, bad = tool.normalise_citations(answer)

    assert bad == []
    assert "Wrong Title" not in rewritten
    assert (
        "[来源: 《Supervised Contrastive Learning》, paper_id: 9, "
        "Section: 4.1 Classification Accuracy, Block Index: 1]"
    ) in rewritten


def test_unknown_paper_id_is_reported():
    tool = _tool(multi=True, paper_id=None)
    answer = (
        "[来源: 《Nope》, paper_id: 99, "
        "Section: 4.1 Classification Accuracy, Block Index: 1]"
    )

    rewritten, bad = tool.normalise_citations(answer)

    assert len(bad) == 1
    assert "[来源校验失败:" in rewritten


def test_citation_without_a_section_is_demoted():
    tool = _tool()

    rewritten, bad = tool.normalise_citations(
        "[来源: 《Supervised Contrastive Learning》, paper_id: 9]"
    )

    assert bad == ["[来源: 《Supervised Contrastive Learning》, paper_id: 9]"]
    assert "[来源校验失败:" in rewritten


def test_full_width_colons_are_accepted():
    tool = _tool()

    rewritten, bad = tool.normalise_citations(
        "[来源：Section：4.1 Classification Accuracy, Block Index：1]"
    )

    assert bad == []
    assert (
        "[来源: Section: 4.1 Classification Accuracy, Block Index: 1]"
        in rewritten
    )


def test_prose_that_mentions_a_section_is_left_alone():
    tool = _tool()
    answer = "见 Section: 3.2 的说明。"

    rewritten, bad = tool.normalise_citations(answer)

    assert rewritten == answer
    assert bad == []


def test_ambiguous_section_is_valid_but_not_rewritten():
    tool = _tool()

    rewritten, bad = tool.normalise_citations("[来源: Section: 4]")

    assert bad == []
    assert "[来源: Section: 4]" in rewritten