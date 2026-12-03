<script>
  // Move a storage folder to a bigger disk.
  //
  // The server does the copying and the checking; this page only asks where,
  // shows what a check said, and offers to delete the old copy once the new one
  // has been read back and proven. Nothing here deletes anything by accident:
  // the button that removes files is a separate, later, deliberate click.
  import { api } from './api.js';

  let storage = $state(null);
  let roots = $state([]);
  let rootChoice = $state('models');
  let target = $state('');
  let report = $state(null);
  let jobs = $state([]);
  let error = $state('');
  let note = $state('');
  let busy = $state(false);
  let timer = null;

  const KEYS = ['data', 'models', 'comfyui'];

  function size(bytes) {
    if (!bytes) return '0 B';
    if (bytes >= 1024 ** 3) return `${(bytes / 1024 ** 3).toFixed(1)} GB`;
    if (bytes >= 1024 ** 2) return `${Math.round(bytes / 1024 ** 2)} MB`;
    return `${Math.round(bytes / 1024)} KB`;
  }

  async function load() {
    error = '';
    try {
      storage = await api.storage();
      roots = KEYS.map((key) => ({ key, ...storage.roots[key] }));
    } catch (e) {
      error = e.message;
    }
  }
  load();

  async function refreshJobs() {
    try {
      jobs = (await api.moveJobs()).jobs ?? [];
    } catch {
      // A failed poll is not worth shouting about; the next one is a second away.
      return;
    }
    if (!jobs.some((j) => j.status === 'running') && timer) {
      clearInterval(timer);
      timer = null;
    }
  }

  function startPolling() {
    if (!timer) timer = setInterval(refreshJobs, 1000);
  }

  refreshJobs();

  $effect(() => () => timer && clearInterval(timer));

  const runningFor = (root) => jobs.some((j) => j.status === 'running' && j.root === root);

  async function check() {
    busy = true;
    error = '';
    note = '';
    report = null;
    try {
      report = await api.movePlan(rootChoice, target.trim());
    } catch (e) {
      error = e.message;
    } finally {
      busy = false;
    }
  }

  async function start() {
    busy = true;
    error = '';
    note = '';
    try {
      const res = await api.moveStart(report.root, target.trim());
      note = `Copying ${report.root} to ${res.job.target}. Leave this page open to watch it, ` +
        'but closing it does not stop the copy.';
      report = null;
      startPolling();
      await refreshJobs();
    } catch (e) {
      // The server refused before writing anything, which is the good outcome.
      error = e.message;
      await check();
    } finally {
      busy = false;
    }
  }

  async function stop(job) {
    error = '';
    try {
      await api.cancelMove(job.id);
      await refreshJobs();
    } catch (e) {
      error = e.message;
    }
  }

  async function cleanUp(job) {
    const sure = window.confirm(
      `Delete ${job.source} for good?\n\n` +
        'The library is already reading from the new folder. This only removes the old copy.'
    );
    if (!sure) return;
    error = '';
    try {
      const res = await api.cleanupMove(job.id);
      note = `Removed the old copy — ${size(res.job.freed_bytes)} back on ${job.source}.`;
      await Promise.all([refreshJobs(), load()]);
    } catch (e) {
      error = e.message;
    }
  }
</script>

<h2>Storage</h2>
<p class="dim">
  Models are recorded as <code>models:some/file.gguf</code>, never as a full path, so a folder can move
  to a new disk without rewriting anything. What cannot be undone is a move that pointed at a half-copied
  folder — so the copy is read back and checked first, and the old files stay until you say otherwise.
</p>

{#if note}<p class="ok-text">{note}</p>{/if}
{#if error}<p class="error-text">{error}</p>{/if}

<div class="card">
  <p><strong>Where things live now</strong></p>
  <table>
    <thead>
      <tr><th>Folder</th><th>Path</th><th>Free there</th></tr>
    </thead>
    <tbody>
      {#each roots as r (r.key)}
        <tr>
          <td>{r.key}</td>
          <td class="dim">{r.path}</td>
          <td>{size(r.free_bytes)}</td>
        </tr>
      {/each}
    </tbody>
  </table>
  <p class="dim small">To rename or repoint a folder before any files exist, use Setup → Storage locations.</p>
</div>

<div class="card">
  <p><strong>Move a folder to another disk</strong></p>
  <div class="row">
    <select bind:value={rootChoice} disabled={runningFor(rootChoice)}>
      {#each roots as r (r.key)}
        <option value={r.key}>{r.key} — currently {r.path}</option>
      {/each}
    </select>
    <input
      bind:value={target}
      placeholder="new location, e.g. /mnt/bigdisk/models"
      onkeydown={(e) => e.key === 'Enter' && check()}
    />
    <button onclick={check} disabled={busy || !target.trim() || runningFor(rootChoice)}>Check first</button>
  </div>

  {#if report}
    <div class="plan">
      <p>
        {report.files} file{report.files === 1 ? '' : 's'} · {size(report.bytes)} total ·{' '}
        {size(report.bytes_to_copy)} still to copy · {size(report.free_bytes)} free at the target
      </p>
      {#if report.untracked_files}
        <p class="dim">
          {report.untracked_files} file{report.untracked_files === 1 ? '' : 's'} in that folder are not in the
          model catalogue. They will be copied anyway, and stay listed here if something goes wrong.
        </p>
      {/if}
      {#if report.ok}
        <button class="primary" onclick={start} disabled={busy}>Start the move</button>
        <p class="dim small">
          Nothing is switched over until every file has been read back from the new disk and matched. The old
          folder is left alone until you press “remove the old copy” below.
        </p>
      {:else}
        <ul class="reasons">
          {#each report.reasons as reason (reason.code)}
            <li class="error-text">{reason.message}</li>
          {/each}
        </ul>
        <p class="dim small">Fix what it says above and check again. Nothing has been written yet.</p>
      {/if}
    </div>
  {/if}
</div>

{#if jobs.length}
  <div class="card">
    <p><strong>Moves</strong></p>
    {#each jobs as job (job.id)}
      <div class="job">
        <div class="row">
          <span><strong>{job.root}</strong> <span class="dim">→ {job.target}</span></span>
          <span class="grow"></span>
          {#if job.status === 'running'}
            <button onclick={() => stop(job)}>Stop</button>
          {/if}
        </div>
        {#if job.status === 'running'}
          <progress value={(job.pct ?? 0) / 100} max="1"></progress>
          <p class="dim">
            {job.phase === 'switch' ? 'switching over…' : `${size(job.done_bytes)} of ${size(job.total_bytes)}`}
            · {job.files_done}/{job.files_total} files · {job.pct ?? 0}%
          </p>
        {:else if job.status === 'complete'}
          <p class="ok-text">
            Moved — the library is reading from {job.target}. The old copy is still at {job.source};
            start a model from the new folder, make sure it answers, then clear the old one.
          </p>
          <button class="danger" onclick={() => cleanUp(job)}>Remove the old copy</button>
        {:else if job.status === 'cleaned'}
          <p class="dim">Moved and cleaned up — {size(job.freed_bytes)} freed.</p>
        {:else}
          <p class="error-text">{job.error || job.status}</p>
        {/if}
      </div>
    {/each}
  </div>
{/if}

<style>
  h2 { font-size: 1.2rem; }
  code { font-size: 0.85em; }
  .grow { flex: 1; }
  .small { font-size: 0.78rem; }
  select, input { min-width: 200px; }
  input { flex: 1; }
  .plan { border-top: 1px solid var(--border); margin-top: 10px; padding-top: 10px; }
  .reasons { margin: 8px 0; padding-left: 18px; font-size: 0.85rem; }
  progress { width: 100%; height: 8px; margin: 6px 0 2px; }
  .job { border-top: 1px solid var(--border); padding: 8px 0; }
  .job:first-of-type { border-top: none; }
</style>
