<script>
  // Browse huggingface.co and bring one file home.
  //
  // The server does the asking and the counting; this panel only shows what it
  // said. A download is a job the server owns, so closing the tab does not stop
  // it, and the progress bar is a poll of a real byte counter rather than a
  // guess made in the browser.
  import { api } from './api.js';

  let { onDone = null } = $props();

  let query = $state('');
  let ggufOnly = $state(true);
  let results = $state([]);
  let searching = $state(false);

  let selected = $state(null); // { repo, files }
  let loadingFiles = $state(false);
  let root = $state('models');
  let note = $state('');
  let error = $state('');

  let jobs = $state([]);
  let timer = null;

  // The card and the token are both about the same question: should this file
  // be brought onto this machine at all.
  let card = $state(null);
  let cardLoading = $state(false);
  let cardError = $state('');
  let tokenState = $state(null); // { configured } | null while loading
  let token = $state('');
  let tokenBusy = $state(false);

  const size = (n) => {
    if (!n) return '0 B';
    const units = ['B', 'KB', 'MB', 'GB', 'TB'];
    let i = 0;
    let v = n;
    while (v >= 1024 && i < units.length - 1) {
      v /= 1024;
      i += 1;
    }
    return `${v.toFixed(v >= 10 || i === 0 ? 0 : 1)} ${units[i]}`;
  };

  async function search() {
    if (!query.trim()) return;
    searching = true;
    error = '';
    note = '';
    try {
      const res = await api.hfSearch({ q: query.trim(), limit: 30, gguf_only: ggufOnly });
      results = res.results;
      if (!results.length) note = 'nothing matched — try fewer words';
    } catch (e) {
      error = e.message;
      results = [];
    } finally {
      searching = false;
    }
  }

  async function loadCard(repo) {
    cardLoading = true;
    card = null;
    cardError = '';
    try {
      card = await api.hfCard(repo);
    } catch (e) {
      // A card we could not read is still an answer about that repo — say which.
      cardError = e.message;
    } finally {
      cardLoading = false;
    }
  }

  async function openRepo(repo) {
    loadingFiles = true;
    error = '';
    selected = { repo: repo.repo, files: [], url: repo.url };
    loadCard(repo.repo);
    try {
      const res = await api.hfFiles(repo.repo);
      selected = { repo: repo.repo, files: res.files, url: repo.url };
    } catch (e) {
      error = e.message;
      selected = null;
    } finally {
      loadingFiles = false;
    }
  }

  async function loadToken() {
    try {
      tokenState = await api.hfToken();
    } catch (e) {
      tokenState = { configured: false };
    }
  }

  async function saveToken() {
    tokenBusy = true;
    error = '';
    try {
      tokenState = await api.setHfToken(token.trim());
      token = '';
      note = 'Token saved on this server. It is never shown again — paste a new one to replace it.';
      if (selected) loadCard(selected.repo);
    } catch (e) {
      error = e.message;
    } finally {
      tokenBusy = false;
    }
  }

  async function removeToken() {
    tokenBusy = true;
    error = '';
    try {
      tokenState = await api.deleteHfToken();
      note = 'Token removed. Gated repos are gated again.';
      if (selected) loadCard(selected.repo);
    } catch (e) {
      error = e.message;
    } finally {
      tokenBusy = false;
    }
  }

  loadToken();

  async function grab(file) {
    error = '';
    note = `${file.file} — queued.`;
    try {
      const res = await api.fetchModel(selected.repo, file.file, root);
      note = jobSaid(res.job);
      startPolling();
    } catch (e) {
      error = e.message;
    }
  }

  function jobSaid(job) {
    if (job.status === 'linked') return `${job.file} was already on this machine — linked it into ${job.root}, no download.`;
    if (job.status === 'already') return `${job.file} is already in ${job.root}.`;
    if (job.status === 'running') return `${job.file} is downloading into ${job.root}.`;
    return `${job.file}: ${job.status}`;
  }

  async function cancel(job) {
    try {
      await api.cancelFetch(job.id);
    } catch (e) {
      error = e.message;
    }
  }

  async function refreshJobs() {
    const wasRunning = jobs.filter((j) => j.status === 'running').map((j) => j.id);
    try {
      jobs = (await api.fetchJobs()).jobs ?? [];
    } catch (e) {
      // A failed poll is not worth shouting about; the next one is a second away.
      return;
    }
    const stillRunning = new Set(jobs.filter((j) => j.status === 'running').map((j) => j.id));
    if (wasRunning.some((id) => !stillRunning.has(id)) && onDone) onDone();
    if (!stillRunning.size && timer) {
      clearInterval(timer);
      timer = null;
    }
  }

  function startPolling() {
    if (!timer) timer = setInterval(refreshJobs, 1000);
  }

  refreshJobs().then(() => {
    if (jobs.some((j) => j.status === 'running')) startPolling();
  });

  $effect(() => () => timer && clearInterval(timer));
</script>

<h2>Bring a model in</h2>

<div class="card">
  <div class="row">
    <input
      bind:value={query}
      placeholder="search huggingface.co — hermes, llama 3 8b, gguf…"
      onkeydown={(e) => e.key === 'Enter' && search()}
    />
    <button class="primary" onclick={search} disabled={searching || !query.trim()}>
      {searching ? 'Searching…' : 'Search'}
    </button>
    <label class="check">
      <input type="checkbox" bind:checked={ggufOnly} />
      GGUF only
    </label>
  </div>
  <p class="dim">
    Weights come from whoever uploaded them. Read the model card before the first
    download of a repo you have not used — a decensored finetune is usually a
    decision about licence and safety text, not just about quality.
  </p>
  {#if note}<p class="ok-text">{note}</p>{/if}
  {#if error}<p class="error-text">{error}</p>{/if}
  <details class="token">
    <summary>
      Hugging Face token —
      {tokenState === null ? 'checking…' : tokenState.configured ? 'saved on this server' : 'none'}
    </summary>
    <p class="dim">
      Only needed for repos whose terms you accepted with your own Hugging Face
      account. It is kept in the same encrypted store as the provider keys, sent
      to huggingface.co and nowhere else, and this page never reads it back.
    </p>
    <div class="row">
      <input
        type="password"
        bind:value={token}
        placeholder="hf_…"
        autocomplete="off"
        aria-label="Hugging Face token"
      />
      <button onclick={saveToken} disabled={tokenBusy || token.trim().length < 8}>Save token</button>
      {#if tokenState?.configured}
        <button onclick={removeToken} disabled={tokenBusy}>Remove</button>
      {/if}
    </div>
  </details>
</div>

{#if results.length}
  <table>
    <thead>
      <tr>
        <th>Repository</th>
        <th>What it is</th>
        <th>Downloads</th>
        <th>Likes</th>
        <th>Updated</th>
        <th></th>
      </tr>
    </thead>
    <tbody>
      {#each results as repo (repo.repo)}
        <tr>
          <td>
            <a href={repo.url} target="_blank" rel="noreferrer">{repo.repo}</a>
            {#if repo.gated}<span class="tag warn">gated</span>{/if}
          </td>
          <td class="dim">{repo.task || '—'}</td>
          <td>{repo.downloads.toLocaleString()}</td>
          <td>{repo.likes}</td>
          <td class="dim">{repo.updated ? repo.updated.slice(0, 10) : '—'}</td>
          <td>
            <button onclick={() => openRepo(repo)} disabled={loadingFiles && selected?.repo === repo.repo}>
              Files
            </button>
          </td>
        </tr>
      {/each}
    </tbody>
  </table>
{/if}

{#if card || cardLoading || cardError}
  <div class="card">
    <div class="row">
      <strong>What the uploader says</strong>
      {#if card?.gated}<span class="tag warn">gated</span>{/if}
      <span class="grow"></span>
      {#if card}<a href={card.url} target="_blank" rel="noreferrer">read the whole card</a>{/if}
    </div>
    {#if cardLoading}
      <p class="dim">reading it…</p>
    {:else if card}
      <p class="licence">
        Licence:
        {#if card.licences.length}
          {#each card.licences as licence (licence)}
            <span class="tag">{licence}</span>
          {/each}
        {:else}
          <span class="error-text">none named — {card.licence_note}</span>
        {/if}
        {#if card.custom_terms}
          <span class="dim">and links its own terms file</span>
        {/if}
      </p>
      {#if card.summary}<p class="dim summary">{card.summary}</p>{/if}
    {/if}
    {#if cardError}<p class="error-text">{cardError}</p>{/if}
  </div>
{/if}

{#if selected}
  <div class="card">
    <div class="row">
      <strong>{selected.repo}</strong>
      <span class="grow"></span>
      <label class="dim" for="into">into</label>
      <select id="into" bind:value={root}>
        <option value="models">models — for llama.cpp</option>
        <option value="comfyui">comfyui — for image models</option>
      </select>
      <button
        class="link"
        onclick={() => {
          selected = null;
          card = null;
          cardError = '';
        }}>close</button>
    </div>
    {#if loadingFiles}
      <p class="dim">listing files…</p>
    {:else}
      <table>
        <thead>
          <tr>
            <th>File</th>
            <th>Size</th>
            <th></th>
          </tr>
        </thead>
        <tbody>
          {#each selected.files as file (file.file)}
            <tr>
              <td class={file.model_file ? '' : 'dim'}>{file.file}</td>
              <td>{size(file.bytes)}</td>
              <td>
                {#if file.model_file}
                  <button class="primary" onclick={() => grab(file)}>Download into {root}</button>
                {:else}
                  <span class="dim">not weights</span>
                {/if}
              </td>
            </tr>
          {/each}
        </tbody>
      </table>
      <p class="dim">
        If those bytes are already on this machine under another name, the server
        links them instead of downloading — the job below says which happened.
      </p>
    {/if}
  </div>
{/if}

{#if jobs.length}
  <div class="card">
    <p><strong>Transfers</strong></p>
    {#each jobs as job (job.id)}
      <div class="job">
        <div class="row">
          <span>{job.repo} · {job.file}</span>
          <span class="grow"></span>
          <span class="dim">{job.root}:{job.path}</span>
          {#if job.status === 'running'}
            <button onclick={() => cancel(job)}>Stop</button>
          {/if}
        </div>
        {#if job.status === 'running'}
          <progress value={job.pct / 100} max="1"></progress>
          <p class="dim">{size(job.done_bytes)} of {size(job.total_bytes)} · {job.pct}%</p>
        {:else}
          <p class={job.status === 'failed' || job.status === 'cancelled' ? 'error-text' : 'ok-text'}>
            {job.status === 'complete'
              ? `done — ${size(job.total_bytes)} written to ${job.root}`
              : job.status === 'linked'
                ? 'already had those bytes — linked, nothing downloaded'
                : job.status === 'already'
                  ? 'already in that folder'
                  : job.error || job.status}
          </p>
        {/if}
      </div>
    {/each}
  </div>
{/if}

<style>
  h2 { font-size: 1.2rem; }
  .grow { flex: 1; }
  .check { display: flex; align-items: center; gap: 6px; font-size: 0.85rem; color: var(--text-dim); }
  .check input { width: auto; }
  input { flex: 1; min-width: 200px; }
  .tag {
    border: 1px solid var(--border);
    border-radius: 999px;
    padding: 1px 8px;
    font-size: 0.75rem;
    color: var(--text-dim);
    margin-left: 6px;
  }
  .tag.warn { color: var(--warn, #c88); border-color: var(--warn, #c88); }
  details.token { margin-top: 10px; font-size: 0.85rem; }
  details.token summary { color: var(--text-dim); cursor: pointer; }
  details.token input { margin-top: 8px; }
  .licence { display: flex; flex-wrap: wrap; align-items: center; gap: 6px; margin: 6px 0 0; }
  .summary { margin: 6px 0 0; }
  .link { background: none; border: none; color: var(--accent); padding: 0; }
  progress { width: 100%; height: 8px; margin: 6px 0 2px; }
  .job { border-top: 1px solid var(--border); padding: 8px 0; }
  .job:first-of-type { border-top: none; }
</style>
