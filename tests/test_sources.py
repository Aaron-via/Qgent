import json

import chat_agent as ca


def _tool(*, multi: bool = False, paper_id: int | None = 9) -> ca.ToolBox:
    tool = ca.ToolBox.__new__(ca.ToolBox)
    tool.paper_id = paper_id
    tool.user_id = 1
    tool.multi = multi
    tool._library = {
        9: "Supervised Contrastive Learning",
        11: "Attention Is All You Need",
    }
    tool._turn_sources = []
    tool._turn_source_keys = set()
    return tool


def _sql(*rows: dict) -> str:
    return json.dumps({"row_count": len(rows), "rows": list(rows)})


def _hits(*results: dict) -> str:
    return json.dumps({"results": list(results)})


def test_sql_rows_become_sources_with_the_session_paper():
    tool = _tool()

    tool.note_tool_result(
        "execute_sql",
        _sql(
            {
                "exp_group_id": "e3b0c442",
                "model_name": "SupCon",
                "value": 78.5,
                "evidence_path": "Section: 4.1 Classification Accuracy, Block Index: 1",
            }
        ),
    )

    assert tool.turn_sources() == [
        {
            "paper_id": 9,
            "title": "Supervised Contrastive Learning",
            "evidence_path": (
                "Section: 4.1 Classification Accuracy, Block Index: 1"
            ),
            "snippet": "model_name=SupCon, value=78.5",
            "tool": "execute_sql",
            "from_content": False,
        }
    ]


def test_duplicate_paths_are_recorded_once():
    tool = _tool()
    row = {
        "model_name": "SupCon",
        "evidence_path": "Section: 4.1 Classification Accuracy, Block Index: 1",
    }

    tool.note_tool_result("execute_sql", _sql(row, dict(row)))

    assert len(tool.turn_sources()) == 1


def test_vector_hits_skip_irrelevant_results_and_carry_content():
    tool = _tool()
    payload = _hits(
        {
            "paper_id": 9,
            "paper_title": "Supervised Contrastive Learning",
            "content": "  We use   CIFAR-10.  ",
            "evidence_path": "Section: 4.1 Classification Accuracy, Block Index: 2",
            "relevant": True,
        },
        {
            "paper_id": 9,
            "paper_title": "Supervised Contrastive Learning",
            "content": "unrelated",
            "evidence_path": "Section: 1 Introduction, Block Index: 3",
            "relevant": False,
        },
    )

    tool.note_tool_result("search_chunks", payload)

    sources = tool.turn_sources()
    assert len(sources) == 1
    assert sources[0]["tool"] == "search_chunks"
    assert sources[0]["snippet"] == "We use CIFAR-10."
    assert sources[0]["from_content"] is True


def test_multi_mode_needs_a_paper_id_on_each_row():
    tool = _tool(multi=True, paper_id=None)
    payload = _sql(
        {
            "model_name": "no paper",
            "evidence_path": "Section: 4.1 Classification Accuracy, Block Index: 1",
        },
        {
            "paper_id": 11,
            "model_name": "Transformer",
            "evidence_path": "Section: 5.4 Regularization, Block Index: 1",
        },
    )

    tool.note_tool_result("execute_sql", payload)

    sources = tool.turn_sources()
    assert len(sources) == 1
    assert sources[0]["paper_id"] == 11
    assert sources[0]["title"] == "Attention Is All You Need"


def test_structured_evidence_path_is_normalised():
    tool = _tool()

    tool.note_tool_result(
        "execute_sql",
        _sql(
            {
                "model_name": "SupCon",
                "evidence_path": {
                    "section": "4.1 Classification Accuracy",
                    "block_index": 1,
                },
            }
        ),
    )

    assert (
        tool.turn_sources()[0]["evidence_path"]
        == "Section: 4.1 Classification Accuracy, Block Index: 1"
    )


def test_rows_without_evidence_path_are_ignored():
    tool = _tool()

    tool.note_tool_result("execute_sql", _sql({"model_name": "SupCon", "value": 1}))

    assert tool.turn_sources() == []


def test_error_and_malformed_payloads_are_ignored():
    tool = _tool()

    tool.note_tool_result("execute_sql", json.dumps({"error": "SQL failed"}))
    tool.note_tool_result("execute_sql", "{not json")

    assert tool.turn_sources() == []


def test_begin_turn_clears_the_previous_ledger():
    tool = _tool()
    tool.note_tool_result(
        "execute_sql",
        _sql(
            {
                "paper_id": 9,
                "evidence_path": "Section: 4.1 Classification Accuracy, Block Index: 1",
            }
        ),
    )
    assert tool.turn_sources()

    tool.begin_turn()

    assert tool.turn_sources() == []