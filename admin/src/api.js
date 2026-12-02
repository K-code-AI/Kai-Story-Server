/** Admin API client — same-origin, session-cookie authenticated. */
export class ApiError extends Error {
  constructor(code, message, status, details) {
    super(message);
    this.code = code;
    this.status = status;
    this.details = details;
  }
}

async function req(path, { method = 'GET', body } = {}) {
  const res = await fetch(path, {
    method,
    headers: body !== undefined ? { 'Content-Type': 'application/json' } : {},
    body: body !== undefined ? JSON.stringify(body) : undefined,
    credentials: 'same-origin'
  });
  let data = null;
  try {
    data = await res.json();
  } catch {
    /* no body */
  }
  if (!res.ok) {
    const e = data?.error ?? {};
    throw new ApiError(e.code ?? `http_${res.status}`, e.message ?? 'Request failed', res.status, e.details);
  }
  return data;
}

export const api = {
  info: () => req('/api/v1/system/info'),
  login: (username, password) => req('/api/v1/auth/login', { method: 'POST', body: { username, password } }),
  logout: () => req('/api/v1/auth/logout', { method: 'POST' }),
  me: () => req('/api/v1/auth/me'),
  users: () => req('/api/v1/users'),
  createUser: (u) => req('/api/v1/users', { method: 'POST', body: u }),
  disableUser: (id) => req(`/api/v1/users/${id}`, { method: 'DELETE' }),
  setupStatus: () => req('/api/v1/setup/status'),
  preflight: () => req('/api/v1/system/preflight', { method: 'POST' }),
  storage: () => req('/api/v1/system/storage'),
  setStorage: (roots) => req('/api/v1/system/storage', { method: 'PUT', body: roots }),
  createAdmin: (username, password) => req('/api/v1/setup/admin', { method: 'POST', body: { username, password } }),
  completeSetup: () => req('/api/v1/setup/complete', { method: 'POST' })
};
