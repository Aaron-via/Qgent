from qgent.tasks import TaskRepo


def task(**overrides):
    base = {
        "task_id": "abc",
        "kind": "ingest",
        "state": "queued",
        "stage": "queued",
        "filename": "a.pdf",
        "paper_id": None,
        "title": None,
        "message": "",
        "error": None,
        "log": [],
        "payload": {},
    }
    base.update(overrides)
    return base


def test_queued_and_running_are_processing() -> None:
    assert TaskRepo.to_public(task(state="queued"))["status"] == "processing"
    assert TaskRepo.to_public(task(state="running"))["status"] == "processing"


def test_terminal_states_keep_their_name() -> None:
    assert TaskRepo.to_public(task(state="done"))["status"] == "done"
    assert TaskRepo.to_public(task(state="failed"))["status"] == "failed"


def test_public_shape_matches_the_frontend_contract() -> None:
    public = TaskRepo.to_public(task(paper_id=4, title="T", log=["a", "b"]))
    assert set(public) == {
        "task_id",
        "kind",
        "status",
        "stage",
        "filename",
        "message",
        "log",
        "error",
        "paper_id",
        "title",
    }
    assert public["log"] == ["a", "b"]


def test_invalid_ids_do_not_reach_the_database() -> None:
    repo = TaskRepo(db=None)  # type: ignore[arg-type]
    assert repo.get("not-a-uuid") is None
    assert repo.message("not-a-uuid") == ""
