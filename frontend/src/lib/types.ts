export interface ApiErrorPayload {
  error?: {
    code?: string;
    message?: string;
    details?: unknown;
  };
  detail?: string;
}

export interface UserResponse {
  id: string;
  email: string;
  full_name: string;
  is_active: boolean;
  created_at: string;
  updated_at: string;
}

export interface TokenResponse {
  access_token: string;
  token_type: string;
  expires_in: number;
  user: UserResponse;
}

export interface TokenUsage {
  available: boolean;
  input_tokens: number | null;
  output_tokens: number | null;
  total_tokens: number | null;
  model: string;
}

export interface ToolInfoResponse {
  name: string;
  description: string;
  category: string;
  requires_approval: boolean;
}

export interface ToolExecutionStep {
  tool_name: string;
  call_id: string;
  arguments: Record<string, unknown>;
  output: string;
  status: string;
  duration_ms: number;
}

export interface PendingApprovalPayload {
  turn_batch_id?: string;
  actions?: Array<{
    tool_name: string;
    call_id: string;
    server_id?: string | null;
    arguments: Record<string, unknown>;
  }>;
  approval_ids?: string[];
}

export interface AgentRunRequest {
  message: string;
  conversation_id?: string | null;
  system_instruction?: string | null;
  max_iterations?: number | null;
}

export interface AgentRunResponse {
  conversation_id: string;
  message: string;
  model: string;
  status: string;
  iterations: number;
  tools_used: ToolExecutionStep[];
  usage: TokenUsage;
  pending_approval: PendingApprovalPayload | null;
  created_at: string;
}

export interface ConversationSummary {
  id: string;
  external_key: string | null;
  title: string;
  summary: string | null;
  status: string;
  message_count: number;
  created_at: string;
  updated_at: string;
}

export interface ConversationListResponse {
  conversations: ConversationSummary[];
  total: number;
  limit: number;
  offset: number;
}

export interface ConversationMessage {
  id: string;
  conversation_id: string;
  role: "user" | "assistant" | string;
  content: string;
  model: string | null;
  tool_calls: ToolExecutionStep[] | null;
  usage: TokenUsage | null;
  sequence_number: number;
  created_at: string;
}

export interface ConversationDetailResponse {
  conversation: ConversationSummary;
  messages: ConversationMessage[];
  total_messages: number;
  limit: number;
  offset: number;
}

export interface DocumentItem {
  id: string;
  filename: string;
  file_type: string;
  mime_type: string;
  file_size_bytes: number;
  status: string;
  page_count: number;
  chunk_count: number;
  embedding_model: string | null;
  error_message: string | null;
  created_at: string;
  updated_at: string;
}

export interface DocumentUploadResponse extends DocumentItem {
  deduplicated: boolean;
}

export interface DocumentListResponse {
  documents: DocumentItem[];
  total: number;
}

export interface DocumentStatusResponse {
  id: string;
  filename: string;
  status: string;
  page_count: number;
  chunk_count: number;
  error_message: string | null;
  updated_at: string;
}

export interface CitationSource {
  document_id: string;
  filename: string;
  page_number: number;
  chunk_index: number;
  score: number;
  excerpt: string;
}

export interface DocumentSearchResponse {
  query: string;
  found_context: boolean;
  answer: string;
  citations: CitationSource[];
  usage: TokenUsage | null;
}

export interface MCPServerInfo {
  server_id: string;
  transport: "in_memory" | "stdio" | "streamable_http";
  description: string;
  is_external: boolean;
  enabled: boolean;
  allowed: boolean;
  approved: boolean;
}

export interface MCPServerListResponse {
  servers: MCPServerInfo[];
  total: number;
}

export interface MCPToolInfo {
  server_id: string;
  agent_tool_name: string;
  name: string;
  description: string;
  input_schema: Record<string, unknown>;
  is_external: boolean;
}

export interface MCPResourceInfo {
  server_id: string;
  uri: string;
  name: string;
  description: string;
  mime_type: string | null;
}

export interface MCPPromptInfo {
  server_id: string;
  name: string;
  description: string;
  arguments: string[];
}

export interface MCPServerHealth {
  server_id: string;
  status: "healthy" | "unapproved" | "disabled" | "unreachable" | "error";
  transport: string;
  is_external: boolean;
  tools_count: number;
  resources_count: number;
  prompts_count: number;
  latency_ms: number | null;
  detail: string | null;
  checked_at: string;
}

export interface ApprovalRequestItem {
  id: string;
  conversation_id: string;
  checkpoint_thread_id: string;
  turn_batch_id: string;
  tool_call_id: string;
  tool_name: string;
  server_id: string | null;
  proposed_arguments: Record<string, unknown>;
  action_fingerprint: string;
  approval_status: "pending" | "approved" | "rejected" | "expired" | string;
  execution_status: string;
  execution_result: Record<string, unknown> | null;
  decision_reason: string | null;
  created_at: string;
  expires_at: string;
  decided_at: string | null;
}

export interface ApprovalAuditEvent {
  id: string;
  approval_id: string;
  event_type: string;
  actor_type: string;
  details: Record<string, unknown> | null;
  created_at: string;
}

export interface ApprovalDetailResponse {
  approval: ApprovalRequestItem;
  audit_events: ApprovalAuditEvent[];
}

export interface ApprovalListResponse {
  approvals: ApprovalRequestItem[];
  total: number;
  limit: number;
  offset: number;
}

export interface ApprovalDecisionResponse {
  approval: ApprovalRequestItem;
  resumed: boolean;
  agent_response: AgentRunResponse | null;
}

export interface UserMemoryItem {
  id: string;
  category: "preference" | "project_context" | "workflow_preference" | string;
  memory_key: string;
  content: string;
  source_conversation_id: string | null;
  is_approved: boolean;
  created_at: string;
  updated_at: string;
}

export interface UserMemoryListResponse {
  memories: UserMemoryItem[];
  total: number;
}
