import { describe, expect, it } from "vitest";

import { parseRoute } from "./App";
import { niceMax } from "./components/charts";
import { formatMs, formatPct, formatUsd, lastDays, shortDate } from "./format";

describe("formatting", () => {
  it("formats latency, cost and percentages", () => {
    expect(formatMs(320.4)).toBe("320 ms");
    expect(formatMs(1500)).toBe("1.5 s");
    expect(formatMs(5000)).toBe("5 s");
    expect(formatMs(12_551)).toBe("13 s");
    expect(formatMs(null)).toBe("–");
    expect(formatMs(0)).toBe("0");
    expect(formatUsd(0)).toBe("$0");
    expect(formatUsd(0.00123)).toBe("$0.0012");
    expect(formatUsd(1.5)).toBe("$1.50");
    expect(formatPct(0.2)).toBe("20%");
    expect(formatPct(0.034)).toBe("3.4%");
  });

  it("lists the last N UTC days, oldest first", () => {
    const now = new Date("2026-12-02T23:30:00Z");

    expect(lastDays(3, now)).toEqual(["2026-11-30", "2026-12-01", "2026-12-02"]);
    expect(shortDate("2026-12-02")).toBe("Dec 2");
  });
});

describe("niceMax", () => {
  it("rounds axis maxima up to readable numbers", () => {
    expect(niceMax(0)).toBe(1);
    expect(niceMax(7)).toBe(10);
    expect(niceMax(180)).toBe(200);
    expect(niceMax(0.0031)).toBe(0.005);
  });
});

describe("parseRoute", () => {
  it("maps hashes to pages", () => {
    expect(parseRoute("#/repo/12")).toEqual({ page: "repo", id: 12 });
    expect(parseRoute("#/dashboard")).toEqual({ page: "dashboard" });
    expect(parseRoute("#/classify")).toEqual({ page: "classify" });
    expect(parseRoute("#/repo/abc")).toEqual({ page: "repos" });
    expect(parseRoute("")).toEqual({ page: "repos" });
  });
});
