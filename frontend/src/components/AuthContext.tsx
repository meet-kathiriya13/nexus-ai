"use client";

import React, {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useState,
  useSyncExternalStore,
} from "react";
import { ApiError, nexusApi, onUnauthorized, tokenStore } from "@/lib/api-client";
import type { UserResponse } from "@/lib/types";

interface AuthContextValue {
  user: UserResponse | null;
  token: string | null;
  isLoading: boolean;
  isAuthenticated: boolean;
  sessionError: string | null;
  login: (email: string, password: string) => Promise<void>;
  register: (email: string, fullName: string, password: string) => Promise<void>;
  logout: () => Promise<void>;
  refreshUser: () => Promise<void>;
}

const AuthContext = createContext<AuthContextValue | null>(null);
const emptySubscribe = () => () => {};

function isUnauthorizedApiError(err: unknown): boolean {
  return err instanceof ApiError && err.status === 401;
}

export function AuthProvider({ children }: { children: React.ReactNode }) {
  const hydrated = useSyncExternalStore(
    emptySubscribe,
    () => true,
    () => false
  );
  const [user, setUser] = useState<UserResponse | null>(() => tokenStore.getUser());
  const [token, setToken] = useState<string | null>(() => tokenStore.getToken());
  const [sessionError, setSessionError] = useState<string | null>(null);
  const [isVerifying, setIsVerifying] = useState<boolean>(() =>
    Boolean(tokenStore.getToken())
  );

  const logout = useCallback(async () => {
    const activeToken = tokenStore.getToken();
    if (activeToken) {
      try {
        await nexusApi.auth.logout();
      } catch {
        // Always clear local session state on explicit logout even when network/API fails.
      }
    }
    tokenStore.clear();
    setToken(null);
    setUser(null);
    setSessionError(null);
    setIsVerifying(false);
  }, []);

  const refreshUser = useCallback(async () => {
    const activeToken = tokenStore.getToken();
    if (!activeToken) {
      setToken(null);
      setUser(null);
      setSessionError(null);
      setIsVerifying(false);
      return;
    }
    setIsVerifying(true);
    try {
      const profile = await nexusApi.auth.me();
      tokenStore.setUser(profile);
      setToken(tokenStore.getToken());
      setUser(profile);
      setSessionError(null);
    } catch (err) {
      if (isUnauthorizedApiError(err)) {
        tokenStore.clear();
        setToken(null);
        setUser(null);
        setSessionError(null);
      } else {
        setSessionError(
          err instanceof ApiError
            ? err.message
            : "Unable to verify your session. Please retry."
        );
      }
    } finally {
      setIsVerifying(false);
    }
  }, []);

  useEffect(() => {
    let active = true;
    const unsubscribe = onUnauthorized(() => {
      setToken(null);
      setUser(null);
      setSessionError(null);
      setIsVerifying(false);
    });

    const savedToken = tokenStore.getToken();
    if (savedToken) {
      void (async () => {
        try {
          const profile = await nexusApi.auth.me();
          if (!active) return;
          tokenStore.setUser(profile);
          setToken(tokenStore.getToken());
          setUser(profile);
          setSessionError(null);
        } catch (err) {
          if (!active) return;
          if (isUnauthorizedApiError(err)) {
            tokenStore.clear();
            setToken(null);
            setUser(null);
            setSessionError(null);
          } else {
            setSessionError(
              err instanceof ApiError
                ? err.message
                : "Unable to verify your session. Please retry."
            );
          }
        } finally {
          if (active) setIsVerifying(false);
        }
      })();
    }

    return () => {
      active = false;
      unsubscribe();
    };
  }, []);

  const login = useCallback(async (email: string, password: string) => {
    const res = await nexusApi.auth.login({ email, password });
    tokenStore.setToken(res.access_token);
    tokenStore.setUser(res.user);
    setToken(res.access_token);
    setUser(res.user);
    setSessionError(null);
  }, []);

  const register = useCallback(
    async (email: string, fullName: string, password: string) => {
      await nexusApi.auth.register({ email, full_name: fullName, password });
      await login(email, password);
    },
    [login]
  );

  const activeToken = hydrated ? token : null;
  const activeUser = hydrated ? user : null;
  const isLoading = !hydrated || isVerifying;

  return (
    <AuthContext.Provider
      value={{
        user: activeUser,
        token: activeToken,
        isLoading,
        isAuthenticated: Boolean(activeToken && activeUser),
        sessionError,
        login,
        register,
        logout,
        refreshUser,
      }}
    >
      {children}
    </AuthContext.Provider>
  );
}

export function useAuth(): AuthContextValue {
  const ctx = useContext(AuthContext);
  if (!ctx) {
    throw new Error("useAuth must be used inside AuthProvider");
  }
  return ctx;
}
