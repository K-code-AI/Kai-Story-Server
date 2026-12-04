<script>
  import { onMount } from 'svelte';
  import { api, ApiError } from './api.js';

  /**
   * Which engine Kai draws with, what it has installed, and a picture that
   * proves the wiring.
   *
   * Every control reports the *attempt*, not an acknowledgement. "Saved" is not
   * something a person can check; "ComfyUI 0.3.40, 412 nodes, 3 checkpoints,
   * 11.9 GB free" is. Saving an address that does not answer keeps the address
   * and prints the reason under it, because an engine switched off for the
   * evening is a normal evening — and a Kai that forgot where the engine lives
   * could not notice it coming back.
   *
   * The test render asks for no slot: it belongs to no scene and no story, so
   * proving the wiring does not hang a lighthouse over someone's beat. Players
   * ask for their own pictures from the story screen; choosing the engine is
   * not a player's call because it decides where the machine spends its GPU and
   * what code that engine runs.
   * The asset list is the same pair of questions side by side: what this
   * engine's own folders hold, and what Kai's library holds. ComfyUI only ever
   * reads the folders under its own root, so a LoRA filed in the library folder
   * is real, listed, and unusable — and the one button next to it says which
   * of the two it did ("linked", not "copied", because those differ by
   * gigabytes) and whether the engine listed the file afterwards, which is a
   * separate question from whether the write worked.
   */

  let engine = $state(null);
  let url = $state('');
  let note = $state('');
  let busy = $state(false);

  let assets = $state(null);
  let busyAsset = $state(''); // asset id currently being linked
  let linkNote = $state('');
  let fetchForm = $state({ kind: 'checkpoint', repo: '', file: '' });
  let fetchJob = $state(null);
  let fetchNote = $state('');

  let styles = $state([]);
  let shapes = $state([]);
  let form = $state({ prompt: 'a lighthouse above a grey sea at dusk', style: 'anime', shape: 'scene', checkpoint: '' });
  let job = $state(null);
  let proof = $state(''); // object URL for the finished test render

  let jobs = $state([]);
  let graph = $state('');
  let verdict = $state('');

  const drawing = $derived(job !== null && job.status === 'running');
  const fetching = $derived(fetchJob !== null && fetchJob.status === 'running');

  onMount(() => {
    read();
    presets();
    recent();
    loadAssets();
    // The admin console has no live bus, and a render outlasts a patient
    // glance: ask on its own clock until it settles.
    const timer = setInterval(() => {
      if (job && job.status === 'running') follow();
      if (fetchJob && fetchJob.status === 'running') followFetch();
    }, 2000);
    return () => clearInterval(timer);
  });

  async function read() {
    try {
      engine = await api.imageEngine();
      if (!url.trim()) url = engine.url ?? '';
    } catch (e) {
      note = e instanceof ApiError ? e.message : 'Kai would not say what engine it uses.';
    }
  }

  async function presets() {
    try {
      const res = await api.imagePresets();
      styles = res.styles;
      shapes = res.shapes;
      form.style = res.defaults.style;
      form.shape = res.defaults.shape;
    } catch {
      /* the pickers stay empty; the engine answer above is the headline */
    }
  }

  async function recent() {
    try {
      jobs = (await api.pictureJobs()).jobs.slice(0, 6);
    } catch {
      /* no list is not worth a message over the engine's own */
    }
  }

  async function loadAssets() {
    try {
      assets = await api.imageAssets();
    } catch (e) {
      linkNote = e instanceof ApiError ? e.message : 'Kai would not list the engine’s folders.';
    }
  }

  async function linkAsset(asset, kind) {
    busyAsset = asset.id;
    linkNote = '';
    try {
      const res = await api.linkImageAsset(asset.id, kind.kind);
      linkNote =
        `${asset.display_name}: ${res.method === 'hardlink' ? 'linked' : 'copied'} into ${res.linked}` +
        (res.visible
          ? ' — the engine lists it.'
          : ' — but the engine still does not list it. ComfyUI reads its folders at startup, so restart it before asking for a render.');
      await loadAssets();
    } catch (e) {
      linkNote = e instanceof ApiError ? e.message : 'The file did not move.';
    } finally {
      busyAsset = '';
    }
  }

  async function startFetch() {
    fetchNote = '';
    try {
      const res = await api.fetchImageAsset({
        kind: fetchForm.kind,
        repo: fetchForm.repo.trim(),
        file: fetchForm.file.trim()
      });
      fetchJob = res.job;
      fetchNote = `Downloading into ${res.root}:${res.path}.`;
    } catch (e) {
      fetchNote = e instanceof ApiError ? e.message : 'The download was not accepted.';
    }
  }

  async function followFetch() {
    if (!fetchJob) return;
    try {
      // There is no single-job route; the download list is what Kai keeps.
      const found = (await api.fetchJobs()).jobs.find((j) => j.id === fetchJob.id);
      if (!found) return; // it left the list; the last line we printed stands
      fetchJob = found;
      if (fetchJob.status === 'complete') {
        fetchNote = `${fetchJob.file} landed in ${fetchJob.root}:${fetchJob.path}.`;
        loadAssets();
      } else if (fetchJob.status === 'failed') {
        fetchNote = fetchJob.error ?? 'The download failed.';
      }
    } catch {
      /* keep the last number; the next tick asks again */
    }
  }

  async function save() {
    busy = true;
    note = '';
    try {
      engine = await api.setImageEngine(url.trim());
      presets();
    } catch (e) {
      note = e instanceof ApiError ? e.message : 'That address was not accepted.';
    } finally {
      busy = false;
    }
  }

  async function retest() {
    busy = true;
    note = '';
    try {
      engine = await api.testImageEngine();
    } catch (e) {
      note = e instanceof ApiError ? e.message : 'The engine did not answer.';
    } finally {
      busy = false;
    }
  }

  async function draw() {
    note = '';
    proof = '';
    try {
      job = (await api.generatePicture({
        prompt: form.prompt.trim(),
        style: form.style,
        shape: form.shape,
        checkpoint: form.checkpoint || undefined
      })).job;
    } catch (e) {
      note = e instanceof ApiError ? e.message : 'The ask did not reach Kai.';
    }
  }

  async function follow() {
    if (!job) return;
    try {
      job = (await api.pictureJob(job.id)).job;
      if (job.status === 'complete' && job.media_ref) {
        proof = await api.mediaBlobUrl(job.media_ref);
        recent();
      }
    } catch {
      /* keep the last number; the next tick asks again */
    }
  }

  async function cancel() {
    if (!job) return;
    try {
      job = (await api.cancelPictureJob(job.id)).job;
    } catch (e) {
      note = e instanceof ApiError ? e.message : 'It is still drawing.';
    }
  }

  async function validate() {
    verdict = '';
    let parsed;
    try {
      parsed = JSON.parse(graph);
    } catch {
      verdict = 'That is not JSON, so nothing was sent.';
      return;
    }
    try {
      const res = await api.validateWorkflow(parsed);
      verdict = res.usable
        ? `${res.nodes} nodes, every one of them present here. It would run.`
        : `Missing on this instance: ${res.missing.join(', ')}`;
    } catch (e) {
      verdict = e instanceof ApiError ? e.message : 'The check did not happen.';
    }
  }

  function gib(n) {
    return n === null || n === undefined ? '—' : `${(n / 1024 ** 3).toFixed(1)} GB`;
  }
</script>

<section>
  <h2>Image engine</h2>

  <div class="line">
    <input type="url" bind:value={url} placeholder="http://127.0.0.1:8188" />
    <button class="primary" disabled={busy || !url.trim()} onclick={save}>Save &amp; check</button>
    <button disabled={busy} onclick={retest}>Check again</button>
  </div>

  {#if engine}
    {#if engine.connected}
      <p class="ok">
        ComfyUI {engine.version ?? '(version unknown)'} at {engine.url} ·
        {engine.nodes ?? '?'} nodes · {engine.checkpoints.length}
        {engine.checkpoints.length === 1 ? 'checkpoint' : 'checkpoints'}
      </p>
      {#if engine.devices.length}
        <ul class="devices">
          {#each engine.devices as d (d.name)}
            <li>{d.name} · {gib(d.vram_free)} free of {gib(d.vram_total)}</li>
          {/each}
        </ul>
      {/if}
      {#if engine.checkpoints.length === 0}
        <p class="warn">
          Nothing to draw with: the loader sees no checkpoint. Put a
          <code>.safetensors</code> in ComfyUI's <code>models/checkpoints</code>, fetch one
          below, or link a checkpoint Kai's library already holds.
        </p>
      {/if}
    {:else}
      <p class="warn">{engine.error ?? 'The engine is not answering.'}</p>
      <p class="dim small">The address is kept. Kai draws as soon as it answers again.</p>
    {/if}
  {:else}
    <p class="dim small">No engine set yet. Kai writes words until one is pointed at.</p>
  {/if}

  {#if note}
    <p class="warn">{note}</p>
  {/if}
</section>

<section>
  <h2>What the engine can load</h2>
  <p class="dim small">
    ComfyUI reads the folders under its own root and nowhere else. These are the
    two lists that matter, matched for you: what its loaders offer, and what
    Kai's library already holds.
  </p>

  {#if assets}
    {#if !assets.connected}
      <p class="warn small">{assets.error ?? 'The engine is not answering.'}</p>
      <p class="dim tiny">
        The library side is still true while it is off — including the part that
        explains why the next render would fail.
      </p>
    {/if}

    <div class="kinds">
      {#each assets.kinds as k (k.kind)}
        <div class="kind">
          <div class="khead">
            <b>{k.label}</b>
            <span class="dim tiny">
              {k.visible_count} loadable · {k.held.length} held · {k.folder}
              {#if k.read_from}· via {k.read_from}{/if}
            </span>
          </div>
          <p class="dim tiny note">
            {k.note}{#if k.caveat} · {k.caveat}{/if}
          </p>

          {#if k.visible.length}
            <ul class="names">
              {#each k.visible as name (name)}
                <li>{name}</li>
              {/each}
            </ul>
          {:else}
            <p class="dim tiny">
              {assets.connected ? 'The engine lists none.' : 'Not asked: the engine is off.'}
            </p>
          {/if}

          {#each k.held as a (a.id)}
            <div class="row">
              <span class="nm" title={a.locations.map((l) => l.ref).join(' · ')}>{a.display_name}</span>
              {#if a.visible}
                <span class="badge good">loadable as {a.matched_name}</span>
              {:else if a.missing_everywhere}
                <span class="badge bad">no bytes anywhere</span>
              {:else if a.in_engine_folder}
                <span class="badge">in {k.folder}, not listed</span>
              {:else}
                <span class="badge">{a.locations[0]?.root}:{a.locations[0]?.rel}</span>
              {/if}
              {#if a.linkable}
                <button class="tiny" disabled={busyAsset !== ''} onclick={() => linkAsset(a, k)}>
                  {busyAsset === a.id ? 'Linking…' : `Link into ${k.folder}`}
                </button>
              {/if}
            </div>
          {/each}

          {#if k.unopened.length}
            <p class="warn tiny">
              {k.unopened.join(', ')} {k.unopened.length === 1 ? 'is' : 'are'} in the folder but not
              listed. ComfyUI reads its folders when it starts, so it needs a restart.
            </p>
          {/if}
          {#if k.uncatalogued.length}
            <p class="dim tiny">
              The engine has these and the library has no record of them:
              {k.uncatalogued.join(', ')}. A scan on the Models page gives them a licence, a
              checksum and a size.
            </p>
          {/if}
        </div>
      {/each}
    </div>

    {#if linkNote}
      <p class="dim small">{linkNote}</p>
    {/if}

    <div class="fetch">
      <div class="line">
        <select bind:value={fetchForm.kind} aria-label="kind">
          {#each assets.kinds as k (k.kind)}
            <option value={k.kind}>{k.label}</option>
          {/each}
        </select>
        <input type="text" bind:value={fetchForm.repo} placeholder="repo, like Comfy-Org/stable-diffusion-1.5" />
        <input type="text" bind:value={fetchForm.file} placeholder="file inside it" />
        <button class="primary" disabled={fetching || !fetchForm.repo.trim() || !fetchForm.file.trim()} onclick={startFetch}>
          {fetching ? 'Downloading…' : 'Fetch from Hugging Face'}
        </button>
      </div>
      <p class="dim tiny">
        It lands in the engine's own folder — {assets.engine_root}:{(assets.kinds.find((k) => k.kind === fetchForm.kind)?.folder) ?? 'models'}
        — not in the library folder, because the engine cannot read the library folder.
      </p>
      {#if fetchJob}
        <p class="dim tiny">
          {fetchJob.status}
          {#if fetchJob.pct != null}· {fetchJob.pct}%{/if}
          {#if fetchJob.total_bytes}· {gib(fetchJob.done_bytes)} of {gib(fetchJob.total_bytes)}{/if}
        </p>
      {/if}
      {#if fetchNote}
        <p class="dim small">{fetchNote}</p>
      {/if}
    </div>

    {#if assets.unpickable.length}
      <p class="warn small">
        {assets.unpickable.length} file
        {assets.unpickable.length === 1 ? '' : 's'} Kai can see but will not open:
        {#each assets.unpickable as p (p.id)}
          {p.display_name} ({gib(p.size_bytes)}) · {p.locations[0]}{p.locations.length > 1 ? ` +${p.locations.length - 1} more` : ''}. 
        {/each}
        A <code>.ckpt</code> is a pickle: it runs code when loaded, so its contents are never listed
        and it is never loaded on your behalf.
      </p>
    {/if}
  {:else}
    <p class="dim small">Kai has not listed the engine's folders yet.</p>
  {/if}
</section>

{#if engine?.connected}
  <section>
    <h2>Test render</h2>
    <input type="text" bind:value={form.prompt} placeholder="what should the test picture show?" />
    <div class="line picks">
      <select bind:value={form.style} aria-label="style">
        {#each styles as s (s.id)}
          <option value={s.id}>{s.label}</option>
        {/each}
      </select>
      <select bind:value={form.shape} aria-label="shape">
        {#each shapes as s (s.id)}
          <option value={s.id}>{s.id} · {s.width}×{s.height}</option>
        {/each}
      </select>
      <select bind:value={form.checkpoint} aria-label="checkpoint">
        <option value="">engine default</option>
        {#each engine?.checkpoints ?? [] as c (c)}
          <option value={c}>{c}</option>
        {/each}
      </select>
      {#if drawing}
        <button onclick={cancel}>Stop</button>
      {:else}
        <button class="primary" disabled={!form.prompt.trim()} onclick={draw}>Draw</button>
      {/if}
    </div>

    {#if job}
      <p class="dim small">
        {#if job.status === 'running'}
          {job.progress?.percent == null ? 'queued' : `${Math.round(job.progress.percent)}%`}
          {job.progress?.stage ? ` · ${job.progress.stage}` : ''} · {job.elapsed}s
        {:else if job.status === 'complete'}
          done in {job.elapsed}s · seed {job.seed} · asked for {job.width}×{job.height}
        {:else if job.status === 'cancelled'}
          stopped after {job.elapsed}s
        {:else}
          {job.error ?? 'it failed'}
        {/if}
      </p>
      {#if proof}
        <p class="dim tiny">
          Kept in Kai's own media folder. It hangs on no scene — a test render asks
          for no slot.
        </p>
        <img class="proof" src={proof} alt="the test render" />
      {/if}
    {/if}
  </section>

  {#if jobs.length}
    <section>
      <h2>Last renders</h2>
      <ul class="recent">
        {#each jobs as j (j.id)}
          <li>
            <span class="st" class:good={j.status === 'complete'} class:bad={j.status === 'failed'}>
              {j.status}
            </span>
            <span class="what">{j.prompt}</span>
            {#if j.attached}<span class="dim">{j.attached}</span>{/if}
          </li>
        {/each}
      </ul>
    </section>
  {/if}

  <section>
    <h2>A workflow someone brought</h2>
    <p class="dim small">
      Checked against this instance's own node list, so a missing custom node is an
      answer in a free request instead of a dead queue slot three minutes later.
    </p>
    <textarea rows="6" bind:value={graph} placeholder="the JSON ComfyUI exports"></textarea>
    <div class="line">
      <button disabled={!graph.trim()} onclick={validate}>Check it</button>
    </div>
    {#if verdict}
      <p class="dim small">{verdict}</p>
    {/if}
  </section>
{/if}

<style>
  section {
    margin-bottom: 22px;
  }
  h2 {
    font-size: 0.95rem;
    margin: 0 0 10px;
    color: var(--text-dim);
    text-transform: uppercase;
    letter-spacing: 0.04em;
  }
  .line {
    display: flex;
    gap: 6px;
    flex-wrap: wrap;
    margin-top: 8px;
  }
  input[type='url'],
  input[type='text'] {
    flex: 1;
    min-width: 0;
  }
  .picks select {
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: 8px;
    color: var(--text);
    padding: 6px 8px;
    font-size: 0.82rem;
  }
  .devices {
    list-style: none;
    margin: 6px 0 0;
    padding: 0;
    display: flex;
    gap: 14px;
    flex-wrap: wrap;
    font-size: 0.76rem;
    color: var(--text-dim);
  }
  .ok {
    margin: 8px 0 0;
    font-size: 0.85rem;
    color: var(--ok);
  }
  .warn {
    margin: 8px 0 0;
    font-size: 0.82rem;
    color: var(--warn);
  }
  .small {
    font-size: 0.78rem;
  }
  .tiny {
    font-size: 0.72rem;
  }
  .proof {
    max-width: 260px;
    border-radius: 10px;
    display: block;
    margin-top: 6px;
  }
  .recent {
    list-style: none;
    margin: 0;
    padding: 0;
    display: grid;
    gap: 4px;
    font-size: 0.78rem;
  }
  .recent li {
    display: flex;
    gap: 8px;
    align-items: baseline;
    min-width: 0;
  }
  .what {
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
    color: var(--text-dim);
  }
  .st {
    text-transform: uppercase;
    letter-spacing: 0.04em;
    font-size: 0.66rem;
    color: var(--text-dim);
  }
  .st.good {
    color: var(--ok);
  }
  .st.bad {
    color: var(--warn);
  }
  textarea {
    width: 100%;
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: 8px;
    color: var(--text);
    padding: 8px 10px;
    font-size: 0.76rem;
    font-family: ui-monospace, monospace;
  }
  .kinds {
    display: grid;
    gap: 12px;
    margin-top: 10px;
  }
  .kind {
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 9px 11px;
  }
  .khead {
    display: flex;
    gap: 10px;
    align-items: baseline;
    flex-wrap: wrap;
    font-size: 0.85rem;
  }
  .note {
    margin: 2px 0 0;
  }
  .names {
    list-style: none;
    margin: 6px 0 0;
    padding: 0;
    display: flex;
    gap: 4px 12px;
    flex-wrap: wrap;
    font-size: 0.76rem;
    color: var(--text-dim);
  }
  .row {
    display: flex;
    gap: 8px;
    align-items: baseline;
    margin-top: 5px;
    font-size: 0.78rem;
    min-width: 0;
  }
  .nm {
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
    max-width: 40%;
  }
  .badge {
    font-size: 0.68rem;
    color: var(--text-dim);
    border: 1px solid var(--border);
    border-radius: 999px;
    padding: 1px 7px;
    white-space: nowrap;
  }
  .badge.good {
    color: var(--ok);
    border-color: var(--ok);
  }
  .badge.bad {
    color: var(--warn);
    border-color: var(--warn);
  }
  button.tiny {
    font-size: 0.7rem;
    padding: 3px 8px;
  }
  .fetch {
    margin-top: 12px;
  }
  .fetch input[type='text'] {
    flex: 1;
    min-width: 140px;
  }
</style>
