import type {
  AgentRunRequest,
  AgentRunResponse,
  ApiErrorPayload,
  ApprovalDecisionResponse,
  ApprovalDetailResponse,
  ApprovalListResponse,
  ConversationDetailResponse,
  ConversationListResponse,
  ConversationSummary,
  DocumentListResponse,
  DocumentSearchResponse,
  DocumentStatusResponse,
  DocumentUploadResponse,
  MCPPromptInfo,
  MCPResourceInfo,
  MCPServerHealth,
  MCPServerListResponse,
  MCPToolInfo,
  TokenResponse,
  ToolInfoResponse,
  UserMemoryItem,
  UserMemoryListResponse,
  UserResponse,
} from "./types";

const TOKEN_STORAGE_KEY = "nexus_ai_access_token";
const USER_STORAGE_KEY = "nexus_ai_user_profile";

export function getApiBaseUrl(): string {
  const raw = process.env.NEXT_PUBLIC_API_BASE_URL || "http://localhost:8000/api/v1";
  return raw.replace(/\/+$/, "");
}

export class ApiError extends Error {
  readonly status: number;
  readonly code: string;
  readonly details?: unknown;

  constructor(message: string, status: number, code = "api_error", details?: unknown) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.code = code;
    this.details = details;
  }
}

export const tokenStore = {
  getToken(): string | null {
    if (typeof window === "undefined") return null;
    try {
      return window.sessionStorage.getItem(TOKEN_STORAGE_KEY);
    } catch {
      return null;
    }
  },
  setToken(token: string | null): void {
    if (typeof window === "undefined") return;
    try {
      if (token) {
        window.sessionStorage.setItem(TOKEN_STORAGE_KEY, token);
      } else {
        window.sessionStorage.removeItem(TOKEN_STORAGE_KEY);
      }
    } catch {
      // Ignore storage access errors in constrained contexts
    }
  },
  getUser(): UserResponse | null {
    if (typeof window === "undefined") return null;
    try {
      const raw = window.sessionStorage.getItem(USER_STORAGE_KEY);
      return raw ? (JSON.parse(raw) as UserResponse) : null;
    } catch {
      return null;
    }
  },
  setUser(user: UserResponse | null): void {
    if (typeof window === "undefined") return;
    try {
      if (user) {
        window.sessionStorage.setItem(USER_STORAGE_KEY, JSON.stringify(user));
      } else {
        window.sessionStorage.removeItem(USER_STORAGE_KEY);
      }
    } catch {
      // Ignore storage errors
    }
  },
  clear(): void {
    this.setToken(null);
    this.setUser(null);
  },
};

type UnauthorizedListener = () => void;
const unauthorizedListeners = new Set<UnauthorizedListener>();

export function onUnauthorized(listener: UnauthorizedListener): () => void {
  unauthorizedListeners.add(listener);
  return () => {
    unauthorizedListeners.delete(listener);
  };
}

function notifyUnauthorized(): void {
  tokenStore.clear();
  unauthorizedListeners.forEach((listener) => listener());
}

function extractErrorMessage(payload: ApiErrorPayload | null, status: number): ApiError {
  const errObj = payload?.error;
  const message =
    errObj?.message ||
    payload?.detail ||
    `Request failed with status ${status}.`;
  return new ApiError(message, status, errObj?.code || `http_${status}`, errObj?.details);
}

async function apiRequest<T>(
  path: string,
  options: RequestInit & { skipAuth?: boolean } = {}
): Promise<T> {
  const { skipAuth = false, headers: customHeaders, ...rest } = options;
  const headers = new Headers(customHeaders);
  if (!headers.has("Content-Type") && !(rest.body instanceof FormData)) {
    headers.set("Content-Type", "application/json");
  }
  if (!skipAuth) {
    const token = tokenStore.getToken();
    if (token) {
      headers.set("Authorization", `Bearer ${token}`);
    }
  }

  let response: Response;
  try {
    response = await fetch(`${getApiBaseUrl()}${path}`, {
      ...rest,
      headers,
    });
  } catch (err) {
    throw new ApiError(
      err instanceof Error ? `Network error: ${err.message}` : "Unable to reach backend API.",
      0,
      "network_error"
    );
  }

  if (response.status === 401 && !skipAuth) {
    notifyUnauthorized();
  }

  if (!response.ok) {
    let payload: ApiErrorPayload | null = null;
    try {
      payload = (await response.json()) as ApiErrorPayload;
    } catch {
      payload = null;
    }
    throw extractErrorMessage(payload, response.status);
  }

  if (response.status === 204) {
    return undefined as T;
  }
  return (await response.json()) as T;
}

export async function streamDirectChat(
  params: {
    message: string;
    conversation_id?: string | null;
    system_instruction?: string | null;
  },
  callbacks: {
    onChunk: (delta: string) => void;
    onDone?: () => void;
  },
  signal?: AbortSignal
): Promise<void> {
  const headers = new Headers({ "Content-Type": "application/json" });
  const token = tokenStore.getToken();
  if (token) {
    headers.set("Authorization", `Bearer ${token}`);
  }

  const response = await fetch(`${getApiBaseUrl()}/chat/stream`, {
    method: "POST",
    headers,
    body: JSON.stringify(params),
    signal,
  });

  if (response.status === 401) {
    notifyUnauthorized();
  }
  if (!response.ok || !response.body) {
    let payload: ApiErrorPayload | null = null;
    try {
      payload = (await response.json()) as ApiErrorPayload;
    } catch {
      payload = null;
    }
    throw extractErrorMessage(payload, response.status);
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let currentEvent = "message";

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    const lines = buffer.split("\n");
    buffer = lines.pop() ?? "";
    for (const rawLine of lines) {
      const line = rawLine.trim();
      if (!line) {
        currentEvent = "message";
        continue;
      }
      if (line.startsWith("event:")) {
        currentEvent = line.slice(6).trim() || "message";
        continue;
      }
      if (!line.startsWith("data:")) continue;
      const jsonPart = line.slice(5).trim();
      if (!jsonPart) continue;
      try {
        const evt = JSON.parse(jsonPart) as {
          event?: string;
          type?: string;
          text?: string;
          delta?: string;
          message?: string;
        };
        const evtType =
          currentEvent !== "message"
            ? currentEvent
            : evt.event || evt.type || "message";
        if (evtType === "chunk") {
          callbacks.onChunk(evt.delta || evt.text || "");
        } else if (evtType === "error") {
          throw new ApiError(evt.message || "Streaming error occurred.", 500, "stream_error");
        } else if (evtType === "done") {
          callbacks.onDone?.();
        }
      } catch (e) {
        if (e instanceof ApiError) throw e;
      }
    }
  }
}

export function uploadDocumentWithProgress(
  file: File,
  onProgress?: (percent: number) => void
): Promise<DocumentUploadResponse> {
  return new Promise((resolve, reject) => {
    const formData = new FormData();
    formData.append("file", file);

    const xhr = new XMLHttpRequest();
    xhr.open("POST", `${getApiBaseUrl()}/documents/upload`, true);
    const token = tokenStore.getToken();
    if (token) {
      xhr.setRequestHeader("Authorization", `Bearer ${token}`);
    }

    xhr.upload.onprogress = (evt) => {
      if (evt.lengthComputable && onProgress) {
        onProgress(Math.round((evt.loaded / evt.total) * 100));
      }
    };

    xhr.onload = () => {
      if (xhr.status === 401) {
        notifyUnauthorized();
      }
      let body: unknown = null;
      try {
        body = xhr.responseText ? JSON.parse(xhr.responseText) : null;
      } catch {
        body = null;
      }
      if (xhr.status >= 200 && xhr.status < 300) {
        resolve(body as DocumentUploadResponse);
      } else {
        reject(extractErrorMessage(body as ApiErrorPayload | null, xhr.status));
      }
    };

    xhr.onerror = () => {
      reject(new ApiError("Network error during file upload.", 0, "network_error"));
    };

    xhr.send(formData);
  });
}

export const nexusApi = {
  auth: {
    register(data: { email: string; full_name: string; password: string }): Promise<UserResponse> {
      return apiRequest<UserResponse>("/auth/register", {
        method: "POST",
        body: JSON.stringify(data),
        skipAuth: true,
      });
    },
    login(data: { email: string; password: string }): Promise<TokenResponse> {
      return apiRequest<TokenResponse>("/auth/login", {
        method: "POST",
        body: JSON.stringify(data),
        skipAuth: true,
      });
    },
    me(): Promise<UserResponse> {
      return apiRequest<UserResponse>("/auth/me");
    },
    logout(): Promise<{ status: string; message: string }> {
      return apiRequest<{ status: string; message: string }>("/auth/logout", {
        method: "POST",
      });
    },
  },
  agent: {
    listTools(): Promise<ToolInfoResponse[]> {
      return apiRequest<ToolInfoResponse[]>("/agent/tools");
    },
    run(payload: AgentRunRequest): Promise<AgentRunResponse> {
      return apiRequest<AgentRunResponse>("/agent/run", {
        method: "POST",
        body: JSON.stringify(payload),
      });
    },
  },
  conversations: {
    list(limit = 30, offset = 0): Promise<ConversationListResponse> {
      return apiRequest<ConversationListResponse>(
        `/conversations?limit=${limit}&offset=${offset}`
      );
    },
    create(title?: string): Promise<ConversationSummary> {
      return apiRequest<ConversationSummary>("/conversations", {
        method: "POST",
        body: JSON.stringify({ title: title || null }),
      });
    },
    detail(conversationId: string, limit = 100, offset = 0): Promise<ConversationDetailResponse> {
      return apiRequest<ConversationDetailResponse>(
        `/conversations/${conversationId}?limit=${limit}&offset=${offset}`
      );
    },
    remove(conversationId: string): Promise<{ conversation_id: string; status: string }> {
      return apiRequest(`/conversations/${conversationId}`, { method: "DELETE" });
    },
  },
  documents: {
    upload: uploadDocumentWithProgress,
    list(): Promise<DocumentListResponse> {
      return apiRequest<DocumentListResponse>("/documents");
    },
    status(documentId: string): Promise<DocumentStatusResponse> {
      return apiRequest<DocumentStatusResponse>(`/documents/${documentId}/status`);
    },
    remove(documentId: string): Promise<{ deleted: boolean; document_id: string; vectors_deleted: number }> {
      return apiRequest(`/documents/${documentId}`, { method: "DELETE" });
    },
    search(payload: {
      query: string;
      top_k?: number;
      generate_answer?: boolean;
    }): Promise<DocumentSearchResponse> {
      return apiRequest<DocumentSearchResponse>("/documents/search", {
        method: "POST",
        body: JSON.stringify(payload),
      });
    },
  },
  mcp: {
    servers(): Promise<MCPServerListResponse> {
      return apiRequest<MCPServerListResponse>("/mcp/servers");
    },
    health(serverId: string): Promise<MCPServerHealth> {
      return apiRequest<MCPServerHealth>(`/mcp/servers/${encodeURIComponent(serverId)}/health`);
    },
    tools(): Promise<{ tools: MCPToolInfo[]; total: number }> {
      return apiRequest("/mcp/tools");
    },
    resources(): Promise<{ resources: MCPResourceInfo[]; total: number }> {
      return apiRequest("/mcp/resources");
    },
    prompts(): Promise<{ prompts: MCPPromptInfo[]; total: number }> {
      return apiRequest("/mcp/prompts");
    },
  },
  approvals: {
    list(status?: string): Promise<ApprovalListResponse> {
      const qs = status ? `?status=${encodeURIComponent(status)}` : "";
      return apiRequest<ApprovalListResponse>(`/approvals${qs}`);
    },
    detail(approvalId: string): Promise<ApprovalDetailResponse> {
      return apiRequest<ApprovalDetailResponse>(`/approvals/${approvalId}`);
    },
    approve(approvalId: string, reason?: string): Promise<ApprovalDecisionResponse> {
      return apiRequest<ApprovalDecisionResponse>(`/approvals/${approvalId}/approve`, {
        method: "POST",
        body: JSON.stringify({ reason: reason || null }),
      });
    },
    reject(approvalId: string, reason?: string): Promise<ApprovalDecisionResponse> {
      return apiRequest<ApprovalDecisionResponse>(`/approvals/${approvalId}/reject`, {
        method: "POST",
        body: JSON.stringify({ reason: reason || null }),
      });
    },
  },
  memory: {
    list(): Promise<UserMemoryListResponse> {
      return apiRequest<UserMemoryListResponse>("/memory");
    },
    upsert(payload: {
      category: string;
      memory_key: string;
      content: string;
    }): Promise<UserMemoryItem> {
      return apiRequest<UserMemoryItem>("/memory", {
        method: "POST",
        body: JSON.stringify(payload),
      });
    },
    remove(memoryId: string): Promise<{ memory_id: string; status: string }> {
      return apiRequest(`/memory/${memoryId}`, { method: "DELETE" });
    },
  },
};
