import { describe, expect, it } from "vitest";

import { githubLineUrl, labelUrl, splitCitations } from "./citations";

const REPO = "https://github.com/pallets/itsdangerous";

describe("splitCitations", () => {
  it("splits text around [path:start-end] citations", () => {
    expect(splitCitations("Checked in [src/signer.py:227-242] first.")).toEqual([
      { kind: "text", text: "Checked in " },
      { kind: "cite", label: "[src/signer.py:227-242]", path: "src/signer.py", start: 227, end: 242 },
      { kind: "text", text: " first." },
    ]);
  });

  it("leaves text without citations alone, including look-alikes", () => {
    expect(splitCitations("see [the docs] or [a:b]")).toEqual([
      { kind: "text", text: "see [the docs] or [a:b]" },
    ]);
  });
});

describe("githubLineUrl", () => {
  it("links to the exact lines on the default branch", () => {
    expect(githubLineUrl(REPO, "src/itsdangerous/signer.py", 10, 40)).toBe(
      `${REPO}/blob/HEAD/src/itsdangerous/signer.py#L10-L40`,
    );
  });

  it("encodes each path segment", () => {
    expect(githubLineUrl(REPO, "docs/my file#1.md", 1, 2)).toBe(
      `${REPO}/blob/HEAD/docs/my%20file%231.md#L1-L2`,
    );
  });

  it.each([
    ["javascript:alert(1)//github.com/a/b", "x.py"],
    ["https://evil.com/a/b", "x.py"],
    ["https://github.com/a/b/../c", "x.py"],
    [REPO, "../../etc/passwd"],
    [REPO, "/abs/path.py"],
  ])("refuses unsafe repo %s or path %s", (repo, path) => {
    expect(githubLineUrl(repo, path, 1, 2)).toBeNull();
  });
});

describe("labelUrl", () => {
  it("parses source labels", () => {
    expect(labelUrl(REPO, "README.md:1-40")).toBe(`${REPO}/blob/HEAD/README.md#L1-L40`);
    expect(labelUrl(REPO, "not a label")).toBeNull();
  });
});
