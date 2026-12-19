/** Admin API client — same-origin, session-cookie authenticated. */
export class ApiError extends Error {
  constructor(code, message, status, details) {
    super(message);
    this.code = code;
    this.status = status;
    this.details = details;
  }
}

function qs(params) {
  const pairs = Object.entries(params).filter(([, v]) => v !== '' && v != null);
  return pairs.length ? `?${new URLSearchParams(pairs).toString()}` : '';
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
  login: (username, password) => req('/api/v1/auth/login', { method: 'POST', body: { username, password, portal: 'admin' } }),
  logout: () => req('/api/v1/auth/logout', { method: 'POST' }),
  me: () => req('/api/v1/auth/me'),
  users: () => req('/api/v1/users'),
  createUser: (u) => req('/api/v1/users', { method: 'POST', body: u }),
  disableUser: (id) => req(`/api/v1/users/${id}`, { method: 'DELETE' }),
  setupStatus: () => req('/api/v1/setup/status'),
  preflight: () => req('/api/v1/system/preflight', { method: 'POST' }),
  gpu: () => req('/api/v1/system/gpu'),
  setGpuPolicy: (policy, basalt_url) => req('/api/v1/system/gpu', { method: 'PUT', body: basalt_url === undefined ? { policy } : { policy, basalt_url } }),
  storage: () => req('/api/v1/system/storage'),
  setStorage: (roots) => req('/api/v1/system/storage', { method: 'PUT', body: roots }),

  // moving a folder to another disk
  movePlan: (root, target) => req(`/api/v1/system/move/plan${qs({ root, target })}`),
  moveStart: (root, target) => req('/api/v1/system/move', { method: 'POST', body: { root, target } }),
  moveJobs: () => req('/api/v1/system/moves'),
  cleanupMove: (id) => req(`/api/v1/system/moves/${id}/cleanup`, { method: 'POST' }),
  cancelMove: (id) => req(`/api/v1/system/moves/${id}`, { method: 'DELETE' }),
  createAdmin: (username, password) => req('/api/v1/setup/admin', { method: 'POST', body: { username, password } }),
  completeSetup: () => req('/api/v1/setup/complete', { method: 'POST' }),

  // AI gateway
  aiKinds: () => req('/api/v1/ai/kinds'),
  providers: () => req('/api/v1/ai/providers'),
  createProvider: (p) => req('/api/v1/ai/providers', { method: 'POST', body: p }),
  deleteProvider: (id) => req(`/api/v1/ai/providers/${id}`, { method: 'DELETE' }),
  profiles: () => req('/api/v1/ai/profiles'),
  createProfile: (p) => req('/api/v1/ai/profiles', { method: 'POST', body: p }),
  deleteProfile: (id) => req(`/api/v1/ai/profiles/${id}`, { method: 'DELETE' }),
  probeProfile: (id) => req(`/api/v1/ai/profiles/${id}/probe`, { method: 'POST' }),
  testProfile: (id, prompt) => req('/api/v1/ai/test', { method: 'POST', body: { profile_id: id, prompt } }),
  tasks: () => req('/api/v1/ai/tasks'),
  assignTask: (task, profileId) =>
    req(`/api/v1/ai/tasks/${task}`, { method: 'PUT', body: { task, profile_id: profileId } }),
  presets: () => req('/api/v1/ai/presets'),
  upsertPreset: (name, params) => req('/api/v1/ai/presets', { method: 'POST', body: { name, params } }),
  choosePreset: (task, name) => req(`/api/v1/ai/tasks/${task}/preset/${encodeURIComponent(name)}`, { method: 'PUT' }),
  probeEndpoint: (base_url, api_key) => req('/api/v1/ai/probe', { method: 'POST', body: { base_url, api_key } }),

  // runtime
  tiers: () => req('/api/v1/runtime/tiers'),
  llamacpp: () => req('/api/v1/runtime/llamacpp'),
  createInstance: (i) => req('/api/v1/runtime/llamacpp/instances', { method: 'POST', body: i }),
  startInstance: (id) => req(`/api/v1/runtime/llamacpp/instances/${id}/start`, { method: 'POST' }),
  stopInstance: (id) => req(`/api/v1/runtime/llamacpp/instances/${id}/stop`, { method: 'POST' }),
  deleteInstance: (id) => req(`/api/v1/runtime/llamacpp/instances/${id}`, { method: 'DELETE' }),
  instanceHealth: (id) => req(`/api/v1/runtime/llamacpp/instances/${id}/health`),
  setLlamaBinary: (path) => req('/api/v1/runtime/llamacpp/binary', { method: 'POST', body: { path } }),
  installLlama: () => req('/api/v1/runtime/llamacpp/install', { method: 'POST' }),
  downloadModel: (body) => req('/api/v1/runtime/models/download', { method: 'POST', body }),

  // model library
  libraryAssets: (params = {}) => req(`/api/v1/library/assets${qs(params)}`),
  libraryAsset: (id) => req(`/api/v1/library/assets/${id}`),
  libraryReport: () => req('/api/v1/library/report'),
  libraryScan: (root) => req('/api/v1/library/scan', { method: 'POST', body: { root } }),
  libraryPreview: (path) => req('/api/v1/library/preview', { method: 'POST', body: { path } }),
  libraryPlace: (id, root, path) =>
    req(`/api/v1/library/assets/${id}/place`, { method: 'POST', body: { root, path } }),
  libraryForget: (id, deleteFiles = false) =>
    req(`/api/v1/library/assets/${id}${qs({ delete_files: deleteFiles || undefined })}`, {
      method: 'DELETE'
    }),

  // hugging face
  hfSearch: (params = {}) => req(`/api/v1/library/hf/search${qs(params)}`),
  hfCard: (repo, revision) => req(`/api/v1/library/hf/card${qs({ repo, revision })}`),
  hfFiles: (repo, revision) => req(`/api/v1/library/hf/files${qs({ repo, revision })}`),
  hfToken: () => req('/api/v1/library/hf/token'),
  setHfToken: (token) => req('/api/v1/library/hf/token', { method: 'PUT', body: { token } }),
  deleteHfToken: () => req('/api/v1/library/hf/token', { method: 'DELETE' }),
  fetchModel: (repo, file, root, path) =>
    req('/api/v1/library/fetch', { method: 'POST', body: { repo, file, root, path } }),
  fetchJobs: () => req('/api/v1/library/jobs'),
  cancelFetch: (id) => req(`/api/v1/library/jobs/${id}`, { method: 'DELETE' }),

  // wizard step 5 — the three doors to pictures (§2c)
  setupComfyui: () => req('/api/v1/setup/comfyui'),
  installComfyui: () => req('/api/v1/setup/comfyui/install', { method: 'POST' }),
  cancelComfyuiInstall: () => req('/api/v1/setup/comfyui/cancel', { method: 'POST' }),
  skipComfyui: () => req('/api/v1/setup/comfyui/skip', { method: 'POST' }),
  connectComfyui: (base_url, dir) =>
    req('/api/v1/setup/comfyui/connect', { method: 'POST', body: { base_url, dir: dir || null } }),
  fetchDefaultCheckpoint: () => req('/api/v1/setup/comfyui/checkpoint', { method: 'POST' }),
  startComfyui: () => req('/api/v1/setup/comfyui/start', { method: 'POST' }),
  stopComfyui: () => req('/api/v1/setup/comfyui/stop', { method: 'POST' }),
  repairComfyui: () => req('/api/v1/setup/comfyui/repair', { method: 'POST' }),

  events: (afterSeq) => req(`/api/v1/events?after_seq=${afterSeq}`),

  // images — the engine, the asks, and where the pictures landed
  imageEngine: () => req('/api/v1/images/engine'),
  setImageEngine: (base_url) => req('/api/v1/images/engine', { method: 'PUT', body: { base_url } }),
  testImageEngine: () => req('/api/v1/images/engine/test', { method: 'POST' }),
  imagePresets: () => req('/api/v1/images/presets'),
  validateWorkflow: (workflow) =>
    req('/api/v1/images/workflow/validate', { method: 'POST', body: { workflow } }),
  generatePicture: (body) => req('/api/v1/images/generate', { method: 'POST', body }),
  pictureJob: (id) => req(`/api/v1/images/jobs/${encodeURIComponent(id)}`),
  cancelPictureJob: (id) =>
    req(`/api/v1/images/jobs/${encodeURIComponent(id)}/cancel`, { method: 'POST' }),
  pictureJobs: () => req('/api/v1/images/jobs'),

  /**
   * Picture assets: the engine's folders next to the library's records.
   *
   * `link` writes into the ComfyUI root and answers `hardlink` or `copy`,
   * which differ by gigabytes; it also says whether the engine listed the file
   * afterwards, which is not the same question as whether the write worked.
   * There is no delete here on purpose — deletion belongs on Models, where the
   * other copies and the licence are visible.
   */
  imageAssets: () => req('/api/v1/images/assets'),
  linkImageAsset: (asset_id, kind) =>
    req('/api/v1/images/assets/link', { method: 'POST', body: { asset_id, kind } }),
  fetchImageAsset: (body) => req('/api/v1/images/assets/fetch', { method: 'POST', body }),

  /**
   * A picture behind a storage ref, as an object URL.
   *
   * `/api/v1/media` answers a session or a bearer token, not a bare path, so
   * the bytes come through here and the tag is handed a blob — an image URL
   * that works with no credentials is a URL that also works in somebody
   * else's browser history.
   */
  mediaBlobUrl: async (ref) => {
    const res = await fetch(`/api/v1/media?${new URLSearchParams({ ref }).toString()}`, {
      credentials: 'same-origin'
    });
    if (!res.ok) {
      throw new ApiError('media_unreadable', 'The picture would not load', res.status);
    }
    return URL.createObjectURL(await res.blob());
  }
};
