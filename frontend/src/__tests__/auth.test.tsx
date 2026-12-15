import React from "react";
import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { AuthProvider, useAuth } from "@/components/AuthContext";
import { ProtectedRoute } from "@/components/ProtectedRoute";
import LoginPage from "@/app/login/page";
import RegisterPage from "@/app/register/page";
import { tokenStore } from "@/lib/api-client";
import { mockReplace } from "./setup";

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

describe("Authentication and Protected Routes", () => {
  it("redirects unauthenticated users from ProtectedRoute to /login", async () => {
    render(
      <AuthProvider>
        <ProtectedRoute>
          <div>Secret Dashboard</div>
        </ProtectedRoute>
      </AuthProvider>
    );

    await waitFor(() => {
      expect(mockReplace).toHaveBeenCalledWith("/login");
    });
    expect(screen.queryByText("Secret Dashboard")).not.toBeInTheDocument();
  });

  it("logs in successfully, stores JWT, and redirects to /dashboard", async () => {
    const user = userEvent.setup();
    const fetchMock = vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
      jsonResponse({
        access_token: "jwt-test-token",
        token_type: "bearer",
        expires_in: 3600,
        user: {
          id: "u-1",
          email: "alice@example.com",
          full_name: "Alice Doe",
          is_active: true,
          created_at: "2026-01-01T00:00:00Z",
          updated_at: "2026-01-01T00:00:00Z",
        },
      })
    );

    render(
      <AuthProvider>
        <LoginPage />
      </AuthProvider>
    );

    await user.type(screen.getByLabelText(/work email/i), "alice@example.com");
    await user.type(screen.getByLabelText(/password/i), "StrongPass123!");
    await user.click(screen.getByRole("button", { name: /sign in/i }));

    await waitFor(() => {
      expect(mockReplace).toHaveBeenCalledWith("/dashboard");
    });
    expect(tokenStore.getToken()).toBe("jwt-test-token");
    expect(fetchMock).toHaveBeenCalledTimes(1);
  });

  it("displays backend error message when login fails", async () => {
    const user = userEvent.setup();
    vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
      jsonResponse(
        { error: { code: "unauthorized", message: "Invalid email or password." } },
        401
      )
    );

    render(
      <AuthProvider>
        <LoginPage />
      </AuthProvider>
    );

    await user.type(screen.getByLabelText(/work email/i), "wrong@example.com");
    await user.type(screen.getByLabelText(/password/i), "BadPass123!");
    await user.click(screen.getByRole("button", { name: /sign in/i }));

    expect(await screen.findByRole("alert")).toHaveTextContent("Invalid email or password.");
  });

  it("registers, logs in, and supports logout cleanup", async () => {
    const user = userEvent.setup();
    vi.spyOn(globalThis, "fetch")
      .mockResolvedValueOnce(
        jsonResponse(
          {
            id: "u-2",
            email: "new@example.com",
            full_name: "New User",
            is_active: true,
            created_at: "2026-01-01T00:00:00Z",
            updated_at: "2026-01-01T00:00:00Z",
          },
          201
        )
      )
      .mockResolvedValueOnce(
        jsonResponse({
          access_token: "jwt-new-token",
          token_type: "bearer",
          expires_in: 3600,
          user: {
            id: "u-2",
            email: "new@example.com",
            full_name: "New User",
            is_active: true,
            created_at: "2026-01-01T00:00:00Z",
            updated_at: "2026-01-01T00:00:00Z",
          },
        })
      )
      .mockResolvedValueOnce(
        jsonResponse({ status: "logged_out", message: "Session terminated successfully." })
      );

    function LogoutProbe() {
      const { logout, isAuthenticated } = useAuth();
      return (
        <div>
          <span>{isAuthenticated ? "authed" : "anon"}</span>
          <button type="button" onClick={() => void logout()}>
            DoLogout
          </button>
        </div>
      );
    }

    render(
      <AuthProvider>
        <RegisterPage />
        <LogoutProbe />
      </AuthProvider>
    );

    await user.type(screen.getByLabelText(/full name/i), "New User");
    await user.type(screen.getByLabelText(/work email/i), "new@example.com");
    await user.type(screen.getByLabelText(/password/i), "StrongPass123!");
    await user.click(screen.getByRole("button", { name: /create account/i }));

    await waitFor(() => {
      expect(screen.getByText("authed")).toBeInTheDocument();
    });
    await user.click(screen.getByRole("button", { name: "DoLogout" }));
    await waitFor(() => {
      expect(screen.getByText("anon")).toBeInTheDocument();
    });
    expect(tokenStore.getToken()).toBeNull();
  });

  it("calls backend /auth/logout with Bearer token before clearing local state even on network failure", async () => {
    const user = userEvent.setup();
    tokenStore.setToken("jwt-explicit-logout");
    tokenStore.setUser({
      id: "u-3",
      email: "logout@example.com",
      full_name: "Logout User",
      is_active: true,
      created_at: "2026-01-01T00:00:00Z",
      updated_at: "2026-01-01T00:00:00Z",
    });

    const fetchMock = vi
      .spyOn(globalThis, "fetch")
      // Initial /auth/me succeeds
      .mockResolvedValueOnce(
        jsonResponse({
          id: "u-3",
          email: "logout@example.com",
          full_name: "Logout User",
          is_active: true,
          created_at: "2026-01-01T00:00:00Z",
          updated_at: "2026-01-01T00:00:00Z",
        })
      )
      // Explicit /auth/logout fails due to network outage
      .mockRejectedValueOnce(new TypeError("Failed to fetch"));

    function LogoutButton() {
      const { logout, isAuthenticated } = useAuth();
      return (
        <div>
          <span>{isAuthenticated ? "authed" : "signed-out"}</span>
          <button type="button" onClick={() => void logout()}>
            ExplicitLogout
          </button>
        </div>
      );
    }

    render(
      <AuthProvider>
        <LogoutButton />
      </AuthProvider>
    );

    await waitFor(() => {
      expect(screen.getByText("authed")).toBeInTheDocument();
    });
    await user.click(screen.getByRole("button", { name: "ExplicitLogout" }));

    await waitFor(() => {
      expect(screen.getByText("signed-out")).toBeInTheDocument();
    });
    expect(tokenStore.getToken()).toBeNull();
    const logoutCall = fetchMock.mock.calls[1];
    expect(String(logoutCall[0])).toMatch(/\/auth\/logout$/);
    const headers = new Headers((logoutCall[1] as RequestInit).headers);
    expect(headers.get("Authorization")).toBe("Bearer jwt-explicit-logout");
  });

  it("clears session and redirects on 401 from /auth/me", async () => {
    tokenStore.setToken("jwt-revoked");
    vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
      jsonResponse(
        { error: { code: "unauthorized", message: "Could not validate credentials." } },
        401
      )
    );

    render(
      <AuthProvider>
        <ProtectedRoute>
          <div>Protected Dashboard</div>
        </ProtectedRoute>
      </AuthProvider>
    );

    await waitFor(() => {
      expect(mockReplace).toHaveBeenCalledWith("/login");
    });
    expect(tokenStore.getToken()).toBeNull();
    expect(screen.queryByText("Protected Dashboard")).not.toBeInTheDocument();
  });

  it("preserves local token on 503 from /auth/me and allows retry recovery", async () => {
    const user = userEvent.setup();
    tokenStore.setToken("jwt-valid-during-503");

    const fetchMock = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValueOnce(
        jsonResponse(
          { error: { code: "service_unavailable", message: "Redis temporarily unavailable." } },
          503
        )
      )
      .mockResolvedValueOnce(
        jsonResponse({
          id: "u-4",
          email: "recover@example.com",
          full_name: "Recover User",
          is_active: true,
          created_at: "2026-01-01T00:00:00Z",
          updated_at: "2026-01-01T00:00:00Z",
        })
      );

    render(
      <AuthProvider>
        <ProtectedRoute>
          <div>Recovered Dashboard</div>
        </ProtectedRoute>
      </AuthProvider>
    );

    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent("Redis temporarily unavailable.");
    expect(tokenStore.getToken()).toBe("jwt-valid-during-503");
    expect(mockReplace).not.toHaveBeenCalled();

    await user.click(screen.getByRole("button", { name: /retry/i }));
    await waitFor(() => {
      expect(screen.getByText("Recovered Dashboard")).toBeInTheDocument();
    });
    expect(fetchMock).toHaveBeenCalledTimes(2);
    expect(tokenStore.getToken()).toBe("jwt-valid-during-503");
  });

  it("preserves local token on /auth/me network error and shows retry UI", async () => {
    tokenStore.setToken("jwt-network-glitch");
    vi.spyOn(globalThis, "fetch").mockRejectedValueOnce(new TypeError("Network request failed"));

    render(
      <AuthProvider>
        <ProtectedRoute>
          <div>Dashboard Content</div>
        </ProtectedRoute>
      </AuthProvider>
    );

    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent(/network error/i);
    expect(tokenStore.getToken()).toBe("jwt-network-glitch");
    expect(mockReplace).not.toHaveBeenCalled();
    expect(screen.getByRole("button", { name: /retry/i })).toBeInTheDocument();
  });
});
