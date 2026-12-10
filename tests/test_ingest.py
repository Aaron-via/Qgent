from qgent.ingest import normalise_title


def test_normalise_title_ignores_case_punctuation_and_spacing() -> None:
    assert normalise_title("Attention Is All You Need") == normalise_title(
        "attention is all you need!"
    )
    assert normalise_title("BERT：Pre-training") == "bertpretraining"
