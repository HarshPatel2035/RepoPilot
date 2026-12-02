import { cleanup, render } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";

import { Answer } from "./Answer";

const REPO = "https://github.com/acme/tool";

afterEach(cleanup);

describe("Answer", () => {
  it("renders citations as safe external links", () => {
    const { container } = render(<Answer text="See [src/a.py:3-9]." repoUrl={REPO} />);

    const link = container.querySelector("a");
    expect(link?.getAttribute("href")).toBe(`${REPO}/blob/HEAD/src/a.py#L3-L9`);
    expect(link?.getAttribute("rel")).toContain("noopener");
    expect(link?.textContent).toBe("src/a.py:3-9");
    expect(container.textContent).toBe("See src/a.py:3-9.");
  });

  it("never turns model output into HTML", () => {
    const evil = '<img src=x onerror="alert(1)"> [../x.py:1-2]';

    const { container } = render(<Answer text={evil} repoUrl={REPO} />);

    expect(container.querySelector("img")).toBeNull();
    expect(container.querySelector("a")).toBeNull(); // unsafe path: shown, not linked
    expect(container.textContent).toContain("<img");
  });
});
