"""Build a labelled dataset of GitHub issues: bug / feature / question.

Labels come from each repo's own maintainers, so no hand-labelling is needed. One repo is
held out entirely, to test whether a model learned "what a bug report looks like" in general
or just one project's issue templates.
"""

import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

CLASSES = ("bug", "feature", "question")
# Each repo's own label for each class (checked against the repos' label lists).
REPO_LABELS: dict[str, dict[str, str]] = {
    "facebook/react": {
        "bug": "Type: Bug",
        "feature": "Type: Feature Request",
        "question": "Type: Question",
    },
    "kubernetes/kubernetes": {
        "bug": "kind/bug",
        "feature": "kind/feature",
        "question": "kind/support",
    },
    "tensorflow/tensorflow": {
        "bug": "type:bug",
        "feature": "type:feature",
        "question": "type:support",
    },
    "microsoft/TypeScript": {"bug": "Bug", "feature": "Suggestion", "question": "Question"},
    "pandas-dev/pandas": {"bug": "Bug", "feature": "Enhancement", "question": "Usage Question"},
}
HELD_OUT_REPO = "pandas-dev/pandas"
MAX_TEXT_CHARS = 2_000

_HTML_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
_HEADER = re.compile(r"^\s*#{1,6}\s")  # may be indented, e.g. inside <details> blocks
# Template sections that state the answer outright, e.g. TensorFlow's "### Issue type\n\nBug".
_LEAKY_HEADER = re.compile(r"issue[ _-]?type|type of issue|kind of issue", re.IGNORECASE)

GetJson = Callable[[str, dict[str, Any]], list[dict[str, Any]]]


def clean_issue_text(title: str, body: str | None) -> str:
    """Title + body without HTML comments or sections that name the issue type."""
    kept: list[str] = []
    skipping = False
    for line in _HTML_COMMENT.sub("", body or "").splitlines():
        if _HEADER.match(line):
            skipping = bool(_LEAKY_HEADER.search(line))
        if not skipping and not _LEAKY_HEADER.search(line):  # also "- Issue type: Bug" bullets
            kept.append(line)
    body_text = re.sub(r"\n{3,}", "\n\n", "\n".join(kept)).strip()
    text = f"{title.strip()}\n{body_text}" if body_text else title.strip()
    return text[:MAX_TEXT_CHARS]


def label_for(issue_labels: list[str], label_map: dict[str, str]) -> str | None:
    """The class whose label the issue carries, or None if it has zero or several."""
    matches = [cls for cls, name in label_map.items() if name in issue_labels]
    return matches[0] if len(matches) == 1 else None


def collect_issues(
    get_json: GetJson, repo_labels: dict[str, dict[str, str]], per_class: int
) -> list[dict[str, Any]]:
    """Up to `per_class` issues per (repo, class), newest first. Skips PRs and ambiguous ones."""
    rows: list[dict[str, Any]] = []
    for repo, label_map in repo_labels.items():
        for cls, label in label_map.items():
            taken, page = 0, 1
            while taken < per_class:
                params = {"labels": label, "state": "all", "per_page": 100, "page": page}
                items = get_json(f"/repos/{repo}/issues", params)
                if not items:
                    break
                for item in items:
                    names = [lbl["name"] for lbl in item.get("labels", [])]
                    if "pull_request" in item or label_for(names, label_map) != cls:
                        continue
                    rows.append(
                        {
                            "repo": repo,
                            "number": item["number"],
                            "url": item["html_url"],
                            "label": cls,
                            "created_at": item["created_at"],
                            "text": clean_issue_text(item["title"], item.get("body")),
                        }
                    )
                    taken += 1
                    if taken >= per_class:
                        break
                page += 1
    return rows


def split_dataset(
    rows: list[dict[str, Any]], held_out_repo: str = HELD_OUT_REPO, seed: int = 13
) -> dict[str, list[dict[str, Any]]]:
    """70/15/15 train/val/test split stratified by label, plus the whole held-out repo."""
    from sklearn.model_selection import train_test_split  # training-only dependency

    in_dist = [r for r in rows if r["repo"] != held_out_repo]
    labels = [r["label"] for r in in_dist]
    train, rest = train_test_split(in_dist, test_size=0.3, stratify=labels, random_state=seed)
    val, test = train_test_split(
        rest, test_size=0.5, stratify=[r["label"] for r in rest], random_state=seed
    )
    heldout = [r for r in rows if r["repo"] == held_out_repo]
    return {"train": train, "val": val, "test": test, "heldout": heldout}


def save_jsonl(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
