<script>
  import { api } from './api.js';
  import HuggingFace from './HuggingFace.svelte';

  let assets = $state([]);
  let report = $state(null);
  let error = $state('');
  let note = $state('');
  let busy = $state(false);
  let scanRoot = $state('models');
  let engine = $state('');
  let fmt = $state('');
  let open = $state(null); // expanded asset id
  let placing = $state(null);
  let previewPath = $state('');
  let preview = $state(null);

  const MB = 1024 * 1024;
  const GB = MB * 1024;

  function size(bytes) {
    if (!bytes) return '0 B';
    if (bytes >= GB) return `${(bytes / GB).toFixed(1)} GB`;
    if (bytes >= MB) return `${Math.round(bytes / MB)} MB`;
    return `${Math.round(bytes / 1024)} KB`;
  }

  function shortName(a) {
    const base = (a.locations[0] && a.locations[0].ref.split('/').pop()) || 'model.gguf';
    return base;
  }

  // From the report, not from the rows on screen: a dropdown that only offers
  // what the current filter is showing cannot be used to leave that filter.
  const formats = $derived(report ? Object.keys(report.by_format).sort() : []);

  async function load() {
    busy = true;
    error = '';
    try {
      const [listed, rep] = await Promise.all([
        api.libraryAssets({ engine: engine, fmt: fmt }),
        api.libraryReport()
      ]);
      assets = listed.assets;
      report = rep;
    } catch (e) {
      error = e.message;
    } finally {
      busy = false;
    }
  }

  // One effect for both filters: changing either asks the server again rather
  // than filtering a half-loaded list here.
  $effect(() => {
    void engine;
    void fmt;
    load();
  });

  async function scan() {
    busy = true;
    error = '';
    note = '';
    try {
      const r = await api.libraryScan(scanRoot);
      const bits = [`${r.created.length} new`, `${r.linked.length} already catalogued under another name`, `${r.known} unchanged`];
      if (r.changed.length) bits.push(`${r.changed.length} changed on disk`);
      if (r.unreadable.length) bits.push(`${r.unreadable.length} the system would not let us read`);
      if (r.missing_root) bits.push(`there is no ${r.root} directory at ${r.missing_root}`);
      note = `Looked at ${r.seen} file${r.seen === 1 ? '' : 's'}: ${bits.join(', ')}. Nothing was moved or deleted.`;
      await load();
    } catch (e) {
      error = e.message;
    } finally {
      busy = false;
    }
  }

  function startPlace(a) {
    placing = { asset: a, root: 'comfyui', path: `checkpoints/${shortName(a)}`, method: '' };
  }

  async function doPlace() {
    error = '';
    try {
      const res = await api.libraryPlace(placing.asset.id, placing.root, placing.path);
      placing = { ...placing, method: res.method };
      await load();
    } catch (e) {
      error = e.message;
    }
  }

  async function forget(a) {
    const shared = a.locations.length > 1 ? ` It is in ${a.locations.length} places, all of them.` : '';
    const take = confirm(
      `Forget "${a.display_name || a.checksum.slice(0, 12)}" (${size(a.size_bytes)}).${shared}\n\n` +
        `Press OK to delete the files as well.\nPress Cancel to only remove them from the catalogue.`
    );
    error = '';
    try {
      const res = await api.libraryForget(a.id, take);
      if (res.files_left.length) {
        error = `Left behind: ${res.files_left.join('; ')}`;
      } else {
        note = take ? `Deleted ${res.files_removed} file(s).` : 'Forgotten. The files are still on disk.';
      }
      if (open === a.id) open = null;
      await load();
    } catch (e) {
      error = e.message;
    }
  }

  async function runPreview() {
    error = '';
    preview = null;
    try {
      preview = await api.libraryPreview(previewPath);
    } catch (e) {
      error = e.message;
    }
  }
</script>

<h2>Model library</h2>

{#if report}
  <div class="card">
    <div class="row">
      <span><strong>{report.assets}</strong> distinct model{report.assets === 1 ? '' : 's'}</span>
      <span class="dim">{size(report.distinct_bytes)} of content</span>
      {#each Object.entries(report.by_format) as [name, count] (name)}
        <span class="tag">{name} × {count}</span>
      {/each}
    </div>
    <div class="row roots">
      {#each Object.entries(report.roots) as [name, info] (name)}
        <span class="dim" title={info.path}>
          {name}: {info.exists ? `${size(info.free_bytes)} free` : 'missing'}
        </span>
      {/each}
    </div>
    {#if report.attention.length}
      <p class="status-warn">
        {report.attention.length} model{report.attention.length === 1 ? '' : 's'} need a decision
      </p>
      <ul class="attention">
        {#each report.attention as item (item.id)}
          <li>
            <button class="link" onclick={() => (open = item.id)}>{item.name || `#${item.id}`}</button>
            <span class="dim"> — {item.why.join('; ')}</span>
          </li>
        {/each}
      </ul>
    {/if}
  </div>
{/if}

<div class="card">
  <div class="row">
    <select bind:value={scanRoot} aria-label="root to scan">
      <option value="models">models</option>
      <option value="comfyui">comfyui</option>
      <option value="data">data</option>
    </select>
    <button class="primary" onclick={scan} disabled={busy}>Scan that root</button>
    <span class="grow"></span>
    <select bind:value={engine} aria-label="filter by engine">
      <option value="">any engine</option>
      <option value="llamacpp">llama.cpp</option>
      <option value="comfyui">ComfyUI</option>
      <option value="none">nothing usable</option>
    </select>
    <select bind:value={fmt} aria-label="filter by format">
      <option value="">any format</option>
      {#each formats as name (name)}
        <option value={name}>{name}</option>
      {/each}
    </select>
  </div>
  {#if note}<p class="ok-text">{note}</p>{/if}
  {#if error}<p class="error-text">{error}</p>{/if}
</div>

{#if placing}
  <div class="card">
    <p>
      Put <strong>{placing.asset.display_name || placing.asset.checksum.slice(0, 12)}</strong>
      ({size(placing.asset.size_bytes)}) at another location.
    </p>
    <div class="row">
      <select bind:value={placing.root}>
        <option value="comfyui">comfyui</option>
        <option value="models">models</option>
      </select>
      <input bind:value={placing.path} placeholder="checkpoints/name.gguf" />
      <button class="primary" onclick={doPlace} disabled={!placing.path}>Link it there</button>
      <button onclick={() => (placing = null)}>Done</button>
    </div>
    <p class="dim">
      A link costs nothing: the two names share one set of bytes. Only a different
      filesystem forces a real copy, and the answer below says which happened.
    </p>
    {#if placing.method}
      <p class={placing.method === 'hardlink' ? 'ok-text' : 'status-warn'}>
        {placing.method === 'hardlink'
          ? 'Linked — one set of bytes, two paths.'
          : 'Copied — the two roots are on different filesystems, so this used real disk.'}
      </p>
    {/if}
  </div>
{/if}

<table>
  <thead>
    <tr>
      <th>Model</th>
      <th>Format</th>
      <th>Runs in</th>
      <th>Locations</th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    {#each assets as a (a.id)}
      <tr>
        <td>
          <button class="link" onclick={() => (open = open === a.id ? null : a.id)}>
            {a.display_name || a.checksum.slice(0, 12)}
          </button>
          {#if a.tier}<span class="tag ok">verified {a.tier}</span>{/if}
          {#if a.quant}<span class="tag">{a.quant}</span>{/if}
          <div class="dim">{size(a.size_bytes)}</div>
        </td>
        <td>{a.format}</td>
        <td>
          {#if a.engines.length}{a.engines.join(', ')}{:else}<span class="status-warn">nothing</span>{/if}
        </td>
        <td>
          {#each a.locations as loc (loc.ref)}
            <div class={loc.present ? '' : 'status-fail'}>{loc.ref}</div>
          {/each}
          {#if a.missing_everywhere}<span class="status-fail">bytes are gone</span>{/if}
        </td>
        <td>
          <button onclick={() => startPlace(a)}>Place…</button>
          <button onclick={() => forget(a)}>Forget</button>
        </td>
      </tr>
      {#if open === a.id}
        <tr>
          <td colspan="5" class="detail">
            {#if a.decensor.length}
              <p>
                De-censored by:
                {#each a.decensor as d (d.method)}
                  <span class="tag ok" title={d.evidence}>{d.method}</span>
                {/each}
              </p>
            {/if}
            {#if a.refusal_risk_note}<p class="status-warn">{a.refusal_risk_note}</p>{/if}
            {#each a.notes as n (n)}
              <p class="dim">{n}</p>
            {/each}
            {#each a.locations as loc (loc.ref)}
              <p class="dim">
                {loc.ref} · {loc.origin}
                {#if loc.source_repo}· from {loc.source_repo}{loc.source_revision ? `@${loc.source_revision}` : ''}{/if}
                {#if loc.error}· {loc.error}{/if}
              </p>
            {/each}
            <p class="dim">checksum {a.checksum}</p>
          </td>
        </tr>
      {/if}
    {:else}
      <tr>
        <td colspan="5" class="dim">
          Nothing catalogued yet. Drop models into a root and scan, or look at a file below.
        </td>
      </tr>
    {/each}
  </tbody>
</table>

<div class="card">
  <p class="dim">Look at one file without adding it to anything — useful before moving gigabytes.</p>
  <div class="row">
    <input bind:value={previewPath} placeholder="/mnt/second-drive/models/something.gguf" />
    <button onclick={runPreview} disabled={!previewPath}>Inspect</button>
  </div>
  {#if preview}
    <p>
      <strong>{preview.format}</strong>
      {#if preview.engines.length}· runs in {preview.engines.join(', ')}{:else}· nothing can load it{/if}
      · {size(preview.size_bytes)}
    </p>
    {#each preview.notes as n (n)}
      <p class="dim">{n}</p>
    {/each}
  {/if}
</div>

<HuggingFace onDone={load} />

<style>
  h2 { font-size: 1.2rem; }
  .grow { flex: 1; }
  .roots { flex-wrap: wrap; gap: 16px; margin-top: 8px; }
  .tag {
    border: 1px solid var(--border);
    border-radius: 999px;
    padding: 1px 8px;
    font-size: 0.78rem;
    color: var(--text-dim);
    margin-left: 6px;
  }
  .tag.ok { color: var(--ok); border-color: var(--ok); }
  .attention { margin: 6px 0 0; padding-left: 18px; font-size: 0.9rem; }
  .link { background: none; border: none; color: var(--accent); padding: 0; }
  input { flex: 1; min-width: 160px; }
  .detail { background: var(--bg-raised); }
  .detail p { margin: 4px 0; }
</style>
