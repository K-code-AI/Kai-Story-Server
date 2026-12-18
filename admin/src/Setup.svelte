<script>
  import { onMount } from 'svelte';
  import { api } from './api.js';

  let { setupComplete } = $props();

  let status = $state(null);
  let report = $state(null);
  let storage = $state(null);
  let roots = $state({ data: '', models: '', comfyui: '' });
  let admin = $state({ username: '', password: '' });
  let error = $state('');
  let note = $state('');
  let busy = $state(false);

  async function refresh() {
    error = '';
    try {
      status = await api.setupStatus();
      storage = await api.storage();
      for (const k of Object.keys(roots)) {
        if (!roots[k] && storage?.roots?.[k]) roots[k] = storage.roots[k].path;
      }
      // The endpoint you adopted last time is still adopted: show it, and
      // prefill the form with it, so the page never reads as "not saved".
      providers = await api.providers().catch(() => []);
      if (!byo.base_url && providers.length) byo.base_url = providers[0].base_url;
    } catch (e) {
      error = e.message;
    }
  }
  onMount(refresh);

  async function runPreflight() {
    busy = true;
    error = '';
    try {
      report = await api.preflight();
    } catch (e) {
      error = e.message;
    } finally {
      busy = false;
    }
  }

  async function saveRoots() {
    busy = true;
    error = '';
    note = '';
    try {
      storage = await api.setStorage({ ...roots });
      note = 'Storage roots saved.';
      await refresh();
    } catch (e) {
      error = e.message;
    } finally {
      busy = false;
    }
  }

  async function createAdmin() {
    busy = true;
    error = '';
    try {
      await api.createAdmin(admin.username, admin.password);
      // The Server signs this browser in as the account it just created, so
      // there is nothing to sign back in to — the wizard simply continues.
      note = `Admin created. You are signed in as ${admin.username} now.`;
      await refresh();
    } catch (e) {
      error = e.message;
    } finally {
      busy = false;
    }
  }

  async function finish() {
    busy = true;
    error = '';
    try {
      await api.completeSetup();
      setupComplete = true;
      note = 'Setup complete — the Client is ready to play.';
      await refresh();
    } catch (e) {
      error = e.message;
    } finally {
      busy = false;
    }
  }

  const fmtGb = (b) => (b / 1024 ** 3).toFixed(0) + ' GB';

  // ---- Step 4: AI ----------------------------------------------------
  let tiersData = $state(null);
  let llama = $state(null);
  let byo = $state({ base_url: '', api_key: '', result: null, adopted: '', chosenModel: '' });
  let providers = $state([]);
  let newInstance = $state({ id: '', name: '', model_ref: '', port: 8400, embedding: false });

  async function loadStep4() {
    try {
      [tiersData, llama] = await Promise.all([api.tiers(), api.llamacpp()]);
    } catch (e) {
      error = e.message;
    }
  }

  async function downloadTier(t) {
    error = '';
    note = '';
    try {
      await api.downloadModel({ tier_id: t.id });
      note = `Download started for “${t.model.label}” — watch AI → Recent jobs, then create the instance below.`;
    } catch (e) {
      error = e.message;
    }
  }

  async function downloadEmbedder() {
    error = '';
    try {
      await api.downloadModel({
        hf_repo: tiersData.embedding.hf_repo,
        hf_file: tiersData.embedding.hf_file,
        embedding: true,
      });
      note = 'Embedding model download started — when it lands, memory is wired to it automatically.';
    } catch (e) {
      error = e.message;
    }
  }

  async function byoProbe() {
    byo.result = null;
    error = '';
    try {
      byo.result = await api.probeEndpoint(byo.base_url.trim(), byo.api_key || null);
    } catch (e) {
      error = e.message;
    }
  }

  async function byoAdopt() {
    error = '';
    try {
      const name = `byo-${Date.now().toString(36)}`;
      await api.createProvider({
        kind: 'openai_compat',
        name,
        base_url: byo.base_url.trim(),
        api_key: byo.api_key || null,
      });
      const models = byo.result?.models || [];
      const model = byo.chosenModel || models[0];
      if (!model) throw new Error('No models were listed — add the profile manually on the AI page.');
      const provider = (await api.providers()).find((p) => p.name === name);
      const profile = await api.createProfile({ provider_id: provider.id, model_id: model });
      for (const task of ['narrative', 'dialogue', 'summarize', 'worldgen', 'extraction']) {
        try {
          await api.assignTask(task, profile.id);
        } catch {
          /* one failing task must not abort the rest */
        }
      }
      byo.adopted = `“${model}” is now wired to all chat tasks. Memory (embeddings) still needs an embedding model.`;
    } catch (e) {
      error = e.message;
    }
  }

  // ---- Step 5: pictures --------------------------------------------------
  let comfy = $state(null);
  let connectUrl = $state('http://127.0.0.1:8188');
  let connectDir = $state('');
  let testPrompt = $state('a lighthouse above a grey sea at dusk');
  let testJob = $state(null);

  async function loadStep5() {
    error = '';
    try {
      comfy = await api.setupComfyui();
    } catch (e) {
      error = e.message;
    }
  }

  // A 2.5 GB install outlasts a patient glance, and the admin console has no
  // live bus: ask on its own clock while something is moving.
  $effect(() => {
    if (!comfy?.job || comfy.job.status !== 'running') return;
    const timer = setInterval(async () => {
      try {
        comfy = await api.setupComfyui();
      } catch {
        /* the next tick asks again */
      }
    }, 2000);
    return () => clearInterval(timer);
  });

  $effect(() => {
    if (!testJob || testJob.status !== 'running') return;
    const timer = setInterval(async () => {
      try {
        testJob = (await api.pictureJob(testJob.id)).job;
      } catch {
        /* the next tick asks again */
      }
    }, 2000);
    return () => clearInterval(timer);
  });

  async function installComfy() {
    error = '';
    note = '';
    try {
      const { job } = await api.installComfyui();
      note = `Installing ComfyUI ${job.version} — gigabytes, and its own Python environment. Leave this open or come back to it.`;
      await loadStep5();
    } catch (e) {
      error = e.message;
    }
  }

  async function stopInstall() {
    error = '';
    try {
      await api.cancelComfyuiInstall();
      note = 'Stopped. Picking up where it stopped stays a button on this card.';
      await loadStep5();
    } catch (e) {
      error = e.message;
    }
  }

  async function connectComfy() {
    error = '';
    note = '';
    try {
      comfy = await api.connectComfyui(connectUrl.trim(), connectDir.trim());
      if (!comfy.connected) {
        note = connectDir.trim()
          ? 'The address and folder are kept. Kai starts ComfyUI itself when it draws.'
          : 'The address is kept. Kai draws as soon as it answers.';
      }
    } catch (e) {
      error = e.message;
    }
  }

  async function skipPictures() {
    error = '';
    try {
      comfy = await api.skipComfyui();
      note = 'No pictures for now. The story reads fine without them.';
    } catch (e) {
      error = e.message;
    }
  }

  async function repairComfy() {
    error = '';
    try {
      comfy = await api.repairComfyui();
    } catch (e) {
      error = e.message;
    }
  }

  async function getCheckpoint() {
    error = '';
    try {
      const { job } = await api.fetchDefaultCheckpoint();
      note = `Downloading ${job.file ?? 'the default checkpoint'} into this ComfyUI's own model folder — Models → Recent jobs has the bytes.`;
    } catch (e) {
      error = e.message;
    }
  }

  async function drawTest() {
    error = '';
    try {
      testJob = (await api.generatePicture({ prompt: testPrompt.trim() })).job;
    } catch (e) {
      error = e.message;
    }
  }

  async function instanceAction(fn, msg) {
    error = '';
    try {
      await fn();
      note = msg;
      llama = await api.llamacpp();
    } catch (e) {
      error = e.message;
    }
  }
</script>

<h2>Setup wizard</h2>
<p class="dim">
  Step 5 (pictures) is live; the play QR arrives with M5.
  Status: <strong>{setupComplete ? 'complete ✓' : 'in progress'}</strong>
</p>

{#if note}<p class="ok-text">{note}</p>{/if}
{#if error}<p class="error-text">{error}</p>{/if}

<section class="card">
  <h3>1 · Preflight</h3>
  <button onclick={runPreflight} disabled={busy}>Run hardware check</button>
  {#if report}
    <table>
      <tbody>
        {#each report.checks as c (c.id)}
          <tr>
            <td>{c.label}</td>
            <td class="status-{c.status}">{c.status.toUpperCase()}</td>
            <td class="dim">{c.detail}</td>
          </tr>
        {/each}
      </tbody>
    </table>
  {/if}
</section>

<section class="card">
  <h3>2 · Storage locations</h3>
  {#each ['data', 'models', 'comfyui'] as key (key)}
    <label>
      <span class="dim">
        {key} — {storage?.roots?.[key]
          ? `${fmtGb(storage.roots[key].free_bytes)} free · ${storage.roots[key].chosen ? 'chosen' : 'default'}`
          : key}
      </span>
      <input bind:value={roots[key]} />
    </label>
  {/each}
  <button class="primary" onclick={saveRoots} disabled={busy}>Save storage roots</button>
</section>

{#if !status?.steps?.admin?.done}
  <section class="card">
    <h3>3 · First admin account</h3>
    <label><span class="dim">Username</span><input bind:value={admin.username} /></label>
    <label><span class="dim">Password (min 8 chars)</span><input type="password" bind:value={admin.password} /></label>
    <button
      class="primary"
      onclick={createAdmin}
      disabled={busy || admin.username.length < 3 || admin.password.length < 8}
    >
      Create admin
    </button>
  </section>
{/if}

<section class="card">
  <h3>4 · AI — pick how the story gets told</h3>
  <button onclick={loadStep4} disabled={busy}>Load AI options</button>

  {#if byo.adopted}<p class="ok-text">{byo.adopted}</p>{/if}

  {#if tiersData}
    <h4 class="sub">Use my GPU — curated uncensored tiers</h4>
    <div class="tiers">
      {#each tiersData.tiers as t (t.id)}
        <div class="tier" class:unfit={!t.fits}>
          <div class="tier-head">
            <strong>{t.label}</strong>
            {#if t.fits}
              <span class="ok-text">fits ✓</span>
            {:else}
              <span class="error-text" title={t.fit_reason}>tight</span>
            {/if}
          </div>
          <div class="dim small">{t.model.label}</div>
          <div class="dim small">
            ~{(t.model.size_mb / 1024).toFixed(1)} GB file · ~{(t.estimates.vram_mb / 1024).toFixed(0)} GB VRAM ·
            {t.estimates.tok_per_sec[0]}–{t.estimates.tok_per_sec[1]} tok/s
          </div>
          <ul class="pros"><li>{t.pros.join(' · ')}</li></ul>
          <ul class="cons"><li>{t.cons.join(' · ')}</li></ul>
          <button onclick={() => downloadTier(t)}>Download</button>
        </div>
      {/each}
    </div>
    <p class="dim small">
      Memory also wants a small embedding model (~{tiersData.embedding.size_mb} MB):
      <button class="link" onclick={downloadEmbedder}>download {tiersData.embedding.label}</button>
    </p>

    <h4 class="sub">…or bring your own endpoint (OpenAI-compatible)</h4>
    {#if providers.length}
      <p class="ok-text small">
        Already configured: {providers.map((p) => `${p.name} → ${p.base_url}`).join(' · ')}
      </p>
    {/if}
    <label>
      <span class="dim">Base URL — e.g. https://openrouter.ai/api/v1 or http://192.168.1.20:8080/v1</span>
      <input bind:value={byo.base_url} placeholder="https://…/v1" />
    </label>
    <label>
      <span class="dim">API key (optional, stored encrypted)</span>
      <input type="password" bind:value={byo.api_key} />
    </label>
    <button onclick={byoProbe} disabled={!byo.base_url.trim()}>Probe endpoint</button>
    {#if byo.result}
      {#if byo.result.ok}
        <p class="ok-text">Reachable — {byo.result.models.length} model(s). Test reply: “{byo.result.test_text ?? byo.result.test_error ?? '—'}”</p>
        <label>
          <span class="dim">Model to adopt</span>
          <select bind:value={byo.chosenModel}>
            {#each byo.result.models as m (m)}<option value={m}>{m}</option>{/each}
          </select>
        </label>
        <button class="primary" onclick={byoAdopt}>Adopt & wire all tasks</button>
      {:else}
        <p class="error-text">Probe failed: {byo.result.error}</p>
      {/if}
    {/if}
  {/if}

  {#if llama}
    <h4 class="sub">Local runtime (llama.cpp)</h4>
    <p class="dim small">
      Binary: {llama.binary.installed ? llama.binary.path : 'not installed — set one with Admin → AI or KAI_LLAMA_BIN'}
    </p>
    {#each llama.instances as inst (inst.id)}
      <div class="row-line">
        <span>
          <strong>{inst.name}</strong>
          <span class="dim">· :{inst.port} · {inst.state}{inst.last_error ? ` — ${inst.last_error}` : ''}</span>
        </span>
        <span class="row-actions">
          <button onclick={() => instanceAction(() => api.startInstance(inst.id), 'Start requested')}>Start</button>
          <button onclick={() => instanceAction(() => api.stopInstance(inst.id), 'Stopped')}>Stop</button>
          <button class="danger" onclick={() => instanceAction(() => api.deleteInstance(inst.id), 'Instance removed')}>Remove</button>
        </span>
      </div>
    {/each}
    <div class="form-grid">
      <input placeholder="instance id (e.g. story)" bind:value={newInstance.id} />
      <input placeholder="display name" bind:value={newInstance.name} />
      <input placeholder="model ref (models:file.gguf — see download job)" bind:value={newInstance.model_ref} />
      <button
        class="primary"
        disabled={!newInstance.id || !newInstance.model_ref}
        onclick={() =>
          instanceAction(
            () => api.createInstance({ ...newInstance, port: Number(newInstance.port) || 8400 }),
            'Instance created'
          )}
      >
        Create instance
      </button>
    </div>
  {/if}
</section>

<section class="card">
  <h3>5 · Pictures</h3>
  <button onclick={loadStep5}>Load picture options</button>

  {#if comfy}
    {#if comfy.connected}
      <p class="ok-text">
        Drawing with {comfy.engine.version ?? 'ComfyUI'} at {comfy.url} ·
        {comfy.engine.checkpoints.length}
        {comfy.engine.checkpoints.length === 1 ? 'checkpoint' : 'checkpoints'} in it
      </p>
    {:else if comfy.outcome === 'skipped'}
      <p class="dim">No pictures yet — the story stays text-only. Adding them stays a press away, here.</p>
    {:else if comfy.job && comfy.job.status === 'running'}
      <p class="dim small">{comfy.job.step_label}… {comfy.job.percent}% · {comfy.job.elapsed}s</p>
      <button onclick={stopInstall}>Stop</button>
    {:else if comfy.outcome === 'failed'}
      <p class="error-text">
        It stopped at “{comfy.step_label ?? 'the start'}”: {comfy.error}
      </p>
      <button class="primary" onclick={installComfy}>Pick up where it stopped</button>
    {:else if comfy.repairable}
      <p class="dim">The managed ComfyUI is {comfy.outcome} and not answering.</p>
      <button onclick={repairComfy}>Repair</button>
    {/if}

    {#if !comfy.connected}
      <h4 class="sub">Install it for me</h4>
      <p class="dim small">
        ComfyUI {comfy.version ?? ''} into {comfy.dir}, in its own Python environment, started with
        <code>--lowvram</code> and a VRAM reserve so the story keeps its share of the card.
        Nothing of Kai's is touched, and a half-finished install resumes where it stopped.
      </p>
      <button
        class="primary"
        onclick={installComfy}
        disabled={comfy.job && comfy.job.status === 'running'}
      >
        {comfy.outcome === 'running' ? 'Pick up where it stopped' : 'Install ComfyUI'}
      </button>
      <details>
        <summary class="dim small">what this runs</summary>
        <pre class="plan">{comfy.plan.join('\n')}</pre>
      </details>

      <h4 class="sub">…or connect a ComfyUI that is already running</h4>
      <label>
        <span class="dim">Address — where ComfyUI listens, usually http://127.0.0.1:8188</span>
        <input bind:value={connectUrl} placeholder="http://127.0.0.1:8188" />
      </label>
      <label>
        <span class="dim">
          Folder (optional) — where ComfyUI lives, e.g. /Data/LocalAI/ComfyUI. With it, Kai starts
          the engine itself whenever it is not answering.
        </span>
        <input bind:value={connectDir} placeholder="/path/to/ComfyUI" />
      </label>
      <button onclick={connectComfy} disabled={!connectUrl.trim()}>Connect</button>

      <h4 class="sub">…or skip, text only for now</h4>
      <button onclick={skipPictures}>No pictures for now</button>
    {:else}
      <h4 class="sub">A checkpoint to draw with</h4>
      <p class="dim small">
        {comfy.default_checkpoint.label} (~{(comfy.default_checkpoint.approx_mb / 1024).toFixed(1)} GB)
        into this ComfyUI's own <code>models/checkpoints</code> — the folder the engine can see.
      </p>
      <button onclick={getCheckpoint}>Download {comfy.default_checkpoint.file}</button>

      <h4 class="sub">A test picture</h4>
      <input bind:value={testPrompt} placeholder="what should the test picture show?" />
      <button onclick={drawTest} disabled={!testPrompt.trim() || testJob?.status === 'running'}>
        Draw one
      </button>
      {#if testJob}
        <p class="dim small">
          {#if testJob.status === 'running'}
            {testJob.progress?.percent == null ? 'queued' : `${Math.round(testJob.progress.percent)}%`} · {testJob.elapsed}s
          {:else if testJob.status === 'complete'}
            done in {testJob.elapsed}s · seed {testJob.seed} · saved as {testJob.media_ref}
          {:else}
            {testJob.error ?? 'it failed'}
          {/if}
        </p>
      {/if}
      <p class="dim small">Admin → Images has the same test with the picture next to it.</p>
    {/if}
  {/if}
</section>

<section class="card">
  <h3>7 · Finish</h3>
  <button class="primary" onclick={finish} disabled={busy}>Mark setup complete</button>
</section>

<style>
  h2 { font-size: 1.2rem; }
  h3 { margin-top: 0; font-size: 1rem; }
  h4.sub { margin: 14px 0 6px; font-size: 0.9rem; color: var(--text-dim); }
  label { display: block; margin: 8px 0; }
  label span { display: block; font-size: 0.8rem; margin-bottom: 3px; }
  input { width: 100%; }
  table { margin-top: 10px; }
  .tiers { display: grid; grid-template-columns: repeat(auto-fill, minmax(220px, 1fr)); gap: 10px; }
  .tier {
    border: 1px solid var(--border); border-radius: var(--radius);
    padding: 10px 12px; background: var(--bg-row); font-size: 0.85rem;
  }
  .tier.unfit { opacity: 0.55; }
  .tier-head { display: flex; justify-content: space-between; margin-bottom: 4px; }
  .small { font-size: 0.78rem; }
  .pros, .cons { margin: 4px 0; padding-left: 0; list-style: none; }
  .pros li { color: var(--ok); }
  .cons li { color: var(--text-dim); }
  .link { background: none; border: none; color: var(--accent); text-decoration: underline; padding: 0; }
  .row-line { display: flex; justify-content: space-between; gap: 10px; padding: 6px 0; border-bottom: 1px solid var(--border); flex-wrap: wrap; }
  .row-actions { display: flex; gap: 6px; }
  .row-line button, .form-grid button { padding: 4px 10px; font-size: 0.8rem; }
  .form-grid { display: grid; gap: 8px; margin-top: 10px; }
  .plan { font-size: 0.72rem; overflow-x: auto; color: var(--text-dim); }
  select { background: var(--bg-raised); color: var(--text); border: 1px solid var(--border); border-radius: 8px; padding: 6px 8px; width: 100%; }
</style>
