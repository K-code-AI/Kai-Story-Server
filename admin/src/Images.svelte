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
   */

  let engine = $state(null);
  let url = $state('');
  let note = $state('');
  let busy = $state(false);

  let styles = $state([]);
  let shapes = $state([]);
  let form = $state({ prompt: 'a lighthouse above a grey sea at dusk', style: 'anime', shape: 'scene', checkpoint: '' });
  let job = $state(null);
  let proof = $state(''); // object URL for the finished test render

  let jobs = $state([]);
  let graph = $state('');
  let verdict = $state('');

  const drawing = $derived(job !== null && job.status === 'running');

  onMount(() => {
    read();
    presets();
    recent();
    // The admin console has no live bus, and a render outlasts a patient
    // glance: ask on its own clock until it settles.
    const timer = setInterval(() => {
      if (job && job.status === 'running') follow();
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
          <code>.safetensors</code> in ComfyUI's <code>models/checkpoints</code>, then
          check again.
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
</style>
