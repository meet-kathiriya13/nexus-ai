import "@testing-library/jest-dom/vitest";
import { cleanup } from "@testing-library/react";
import { afterEach, vi } from "vitest";

export const mockPush = vi.fn();
export const mockReplace = vi.fn();
export let mockPathname = "/dashboard";

export function setMockPathname(path: string) {
  mockPathname = path;
}

vi.mock("next/navigation", () => ({
  useRouter: () => ({
    push: mockPush,
    replace: mockReplace,
    prefetch: vi.fn(),
    back: vi.fn(),
  }),
  usePathname: () => mockPathname,
}));

afterEach(() => {
  cleanup();
  window.sessionStorage.clear();
  mockPush.mockReset();
  mockReplace.mockReset();
  vi.restoreAllMocks();
});
