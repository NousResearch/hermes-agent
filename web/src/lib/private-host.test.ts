import { describe, expect, it } from "vitest";
import { isPrivateHost, classifyHost } from "./private-host";

describe("private-host", () => {
  it("detects localhost as private", () => {
    expect(isPrivateHost("localhost")).toBe(true);
    expect(isPrivateHost("127.0.0.1")).toBe(true);
  });
  it("detects private IPv4 ranges", () => {
    expect(isPrivateHost("10.0.0.1")).toBe(true);
    expect(isPrivateHost("192.168.1.1")).toBe(true);
  });
  it("classifies public hosts as public", () => {
    expect(classifyHost("example.com")).toBe("public");
    expect(classifyHost("8.8.8.8")).toBe("public");
  });
});