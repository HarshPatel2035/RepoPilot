from repopilot.classifier.data import (
    MAX_TEXT_CHARS,
    clean_issue_text,
    collect_issues,
    label_for,
    split_dataset,
)

LABELS = {"bug": "Type: Bug", "feature": "Type: Feature", "question": "Type: Question"}


def test_clean_issue_text_removes_label_leaks_and_comments() -> None:
    body = (
        "<!-- Please fill in the template -->\n"
        "### Issue type\n\nBug\n\n"
        "### What happened?\n\nIt crashes on start.\n"
    )

    text = clean_issue_text("App crashes", body)

    assert text.startswith("App crashes\n")
    assert "It crashes on start." in text
    assert "What happened?" in text
    assert "Issue type" not in text
    assert "\nBug" not in text
    assert "Please fill in" not in text


def test_clean_issue_text_removes_indented_issue_type_sections() -> None:
    body = "<details><summary>Click to expand!</summary>\n \n ### Issue Type\n\nFeature Request\n"
    body += " ### Source\n\nbinary\n## Environment\n- Issue type: Bug\n- OS: Linux\n"

    text = clean_issue_text("t", body)

    assert "Feature Request" not in text
    assert "Issue type" not in text
    assert "binary" in text
    assert "OS: Linux" in text


def test_clean_issue_text_handles_missing_body_and_truncates() -> None:
    assert clean_issue_text("Title only", None) == "Title only"
    assert len(clean_issue_text("t", "x" * (MAX_TEXT_CHARS * 2))) == MAX_TEXT_CHARS


def test_label_for_needs_exactly_one_class() -> None:
    assert label_for(["Type: Bug", "Component: DOM"], LABELS) == "bug"
    assert label_for(["Type: Bug", "Type: Feature"], LABELS) is None
    assert label_for(["Component: DOM"], LABELS) is None


def _issue(number: int, labels: list[str], pr: bool = False) -> dict:
    issue = {
        "number": number,
        "html_url": f"https://github.com/a/b/issues/{number}",
        "title": f"Issue {number}",
        "body": "details",
        "labels": [{"name": n} for n in labels],
        "created_at": "2026-01-01T00:00:00Z",
    }
    return {**issue, "pull_request": {}} if pr else issue


def test_collect_issues_pages_skips_prs_and_ambiguous_labels() -> None:
    pages = {
        ("Type: Bug", 1): [_issue(1, ["Type: Bug"]), _issue(2, ["Type: Bug"], pr=True)],
        ("Type: Bug", 2): [_issue(3, ["Type: Bug", "Type: Feature"]), _issue(4, ["Type: Bug"])],
        ("Type: Bug", 3): [],
        ("Type: Feature", 1): [_issue(5, ["Type: Feature"])],
        ("Type: Feature", 2): [],
        ("Type: Question", 1): [],
    }
    calls: list[tuple[str, dict]] = []

    def get_json(path: str, params: dict) -> list[dict]:
        calls.append((path, params))
        return pages[(params["labels"], params["page"])]

    rows = collect_issues(get_json, {"a/b": LABELS}, per_class=10)

    assert [(r["number"], r["label"]) for r in rows] == [(1, "bug"), (4, "bug"), (5, "feature")]
    assert rows[0]["repo"] == "a/b"
    assert calls[0] == (
        "/repos/a/b/issues",
        {"labels": "Type: Bug", "state": "all", "per_page": 100, "page": 1},
    )


def test_collect_issues_stops_at_per_class() -> None:
    def get_json(path: str, params: dict) -> list[dict]:
        if params["labels"] != "Type: Bug":
            return []
        return [_issue(params["page"] * 10 + i, ["Type: Bug"]) for i in range(5)]

    rows = collect_issues(get_json, {"a/b": LABELS}, per_class=7)

    assert len(rows) == 7


def _rows(repo: str, n: int) -> list[dict]:
    labels = ["bug", "feature", "question"]
    return [
        {"repo": repo, "url": f"{repo}/{i}", "label": labels[i % 3], "text": f"text {i}"}
        for i in range(n)
    ]


def test_split_dataset_holds_out_a_repo_and_is_deterministic() -> None:
    rows = _rows("a/main", 300) + _rows("b/held", 30)

    first = split_dataset(rows, held_out_repo="b/held", seed=1)
    second = split_dataset(rows, held_out_repo="b/held", seed=1)

    assert first == second
    assert {r["repo"] for r in first["heldout"]} == {"b/held"}
    assert all(r["repo"] == "a/main" for s in ("train", "val", "test") for r in first[s])
    urls = [r["url"] for s in ("train", "val", "test") for r in first[s]]
    assert len(urls) == len(set(urls)) == 300
    assert (len(first["train"]), len(first["val"]), len(first["test"])) == (210, 45, 45)
    assert {r["label"] for r in first["test"]} == {"bug", "feature", "question"}
