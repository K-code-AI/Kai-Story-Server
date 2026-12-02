<script>
  import { onMount } from 'svelte';
  import { api } from './api.js';

  let kinds = $state({ provider_kinds: [], tasks: [], sampling_params: [] });
  let providers = $state([]);
  let profiles = $state([]);
  let tasks = $state({});
  let presets = $state([]);
  let jobs = $state([]);
  let error = $state('');
  let note = $state('');

  let prov = $state({ kind: 'openai_compat', name: '', base_url: '', api_key: '' });
  let prof = $state({ provider_id: 0, model_id: '' });
  let presetForm = $state({ name: '', json: '{\n  "temperature": 1.0\n}' });
  let testResults = $state({});

  onMount(refresh);

  async function refresh() {
    try {
      [kinds, providers, profiles, tasks, presets] = await Promise.all([
        api.aiKinds(),
        api.providers(),
        api.profiles(),
        api.tasks(),
        api.presets()
      ]);
      if (!prof.provider_id && providers.length) prof.provider_id = providers[0].id;
    } catch (e) {
      error = e.message;
    }
    pollJobs();
  }

  let lastSeq = 0;
  async function pollJobs() {
    try {
      const res = await api.events(lastSeq);
      if (res.items?.length) lastSeq = res.items[res.items.length - 1].seq;
      const progress = (res.items || [])
        .filter((e) => e.type === 'job.progress')
        .slice(-8)
        .reverse();
      if (progress.length) jobs = [...progress, ...jobs].slice(0, 12);
    } catch {
      /* polling is best-effort */
    }
  }

  function flash(msg) {
    note = msg;
    error = '';
    setTimeout(() => (note = ''), 4000);
  }

  async function run(fn, okMsg) {
    error = '';
    try {
      await fn();
      if (okMsg) flash(okMsg);
      await refresh();
    } catch (e) {
      error = e.message;
    }
  }

  const addProvider = () =>
    run(
      () =>
        api
          .createProvider({
            kind: prov.kind,
            name: prov.name.trim(),
            base_url: prov.base_url.trim() || null,
            api_key: prov.api_key || null
          })
          .then(() => {
            prov = { kind: 'openai_compat', name: '', base_url: '', api_key: '' };
          }),
      'Provider added'
    );

  const addProfile = () =>
    run(
      () =>
        api
          .createProfile({ provider_id: Number(prof.provider_id), model_id: prof.model_id.trim() })
          .then(() => (prof.model_id = '')),
      'Model profile added'
    );

  async function testOne(id) {
    testResults[id] = { busy: true };
    try {
      testResults[id] = { busy: false, ...(await api.testProfile(id, 'Reply with the single word: ok')) };
    } catch (e) {
      testResults[id] = { busy: false, ok: false, error: e.message };
    }
  }

  const assign = (task, ev) =>
    run(() => (ev.target.value ? api.assignTask(task, Number(ev.target.value)) : Promise.resolve()));

  const pickPreset = (task, ev) => run(() => api.choosePreset(task, ev.target.value));

  const savePreset = () => {
    let params;
    try {
      params = JSON.parse(presetForm.json);
    } catch {
      error = 'Preset params must be valid JSON';
      return;
    }
    run(() =>
      api.upsertPreset(presetForm.name.trim(), params).then(() => {
        presetForm.name = '';
      })
    , 'Preset saved');
  };

  const profileName = (p) => {
    const provider = providers.find((x) => x.id === p.provider_id);
    return `${p.model_id} (${provider?.name ?? '?'})`;
  };
</script>

<h2>AI</h2>
<p class="dim">Every AI call routes through the gateway: task → model, params filtered by what the model supports.</p>
{#if note}<p class="ok-text">{note}</p>{/if}
{#if error}<p class="error-text">{error}</p>{/if}

<section class="card">
  <h3>Task routing</h3>
  <table>
    <thead>
      <tr><th>Task</th><th>Model</th><th>Preset</th></tr>
    </thead>
    <tbody>
      {#each kinds.tasks as task (task)}
        <tr>
          <td><code>{task}</code></td>
          <td>
            <select onchange={(ev) => assign(task, ev)}>
              <option value="">— auto —</option>
              {#each profiles as p (p.id)}
                <option value={p.id} selected={tasks[task]?.profile_id === p.id}>{profileName(p)}</option>
              {/each}
            </select>
          </td>
          <td>
            <select onchange={(ev) => pickPreset(task, ev)}>
              <option value="">— none —</option>
              {#each presets as pr (pr.id)}
                <option value={pr.name} selected={tasks[task]?.active_preset === pr.name}>{pr.name}</option>
              {/each}
            </select>
          </td>
        </tr>
      {/each}
    </tbody>
  </table>
</section>

<section class="card">
  <h3>Providers</h3>
  {#each providers as p (p.id)}
    <div class="row-line">
      <span><strong>{p.name}</strong> <span class="dim">· {p.kind}{p.base_url ? ` · ${p.base_url}` : ''}{p.has_secret ? ' · 🔒' : ''}</span></span>
      <button class="danger" onclick={() => run(() => api.deleteProvider(p.id), 'Provider removed')}>Remove</button>
    </div>
  {/each}
  <div class="form-grid">
    <select bind:value={prov.kind}>
      {#each kinds.provider_kinds as k (k)}<option>{k}</option>{/each}
    </select>
    <input placeholder="name" bind:value={prov.name} />
    <input placeholder="base_url (openai_compat / llamacpp)" bind:value={prov.base_url} />
    <input placeholder="API key (stored encrypted)" type="password" bind:value={prov.api_key} />
    <button class="primary" onclick={addProvider} disabled={!prov.name.trim()}>Add provider</button>
  </div>
</section>

<section class="card">
  <h3>Model profiles</h3>
  {#each profiles as p (p.id)}
    <div class="row-line">
      <span>
        <strong>{p.model_id}</strong>
        <span class="dim">
          · {providers.find((x) => x.id === p.provider_id)?.name ?? '?'} · ctx {p.caps?.context_length ?? '?'}
          {p.caps?.embeddings ? ' · embed' : ''}
        </span>
      </span>
      <span class="row-actions">
        {#if testResults[p.id]}
          <span class={testResults[p.id].ok ? 'ok-text' : 'error-text'}>
            {testResults[p.id].busy ? 'testing…' : testResults[p.id].ok ? `✓ ${(testResults[p.id].text || '').slice(0, 40)}` : `✗ ${(testResults[p.id].error || '').slice(0, 60)}`}
          </span>
        {/if}
        <button onclick={() => testOne(p.id)}>Test</button>
        <button onclick={() => run(() => api.probeProfile(p.id), 'Probed')}>Probe</button>
        <button class="danger" onclick={() => run(() => api.deleteProfile(p.id), 'Profile removed')}>Remove</button>
      </span>
    </div>
  {/each}
  <div class="form-grid">
    <select bind:value={prof.provider_id}>
      {#each providers as p (p.id)}<option value={p.id}>{p.name}</option>{/each}
    </select>
    <input placeholder="model id (e.g. gpt-oss-20b)" bind:value={prof.model_id} />
    <button class="primary" onclick={addProfile} disabled={!prof.model_id.trim() || !prof.provider_id}>
      Add profile
    </button>
  </div>
</section>

<section class="card">
  <h3>Presets</h3>
  {#each presets as pr (pr.id)}
    <div class="row-line">
      <span><strong>{pr.name}</strong> <span class="dim">{JSON.stringify(pr.params)}</span></span>
    </div>
  {/each}
  <div class="form-grid">
    <input placeholder="preset name" bind:value={presetForm.name} />
    <textarea rows="3" bind:value={presetForm.json}></textarea>
    <button class="primary" onclick={savePreset} disabled={!presetForm.name.trim()}>Save preset</button>
  </div>
</section>

<section class="card">
  <h3>Recent jobs</h3>
  {#if jobs.length === 0}
    <p class="dim">No background jobs yet (model downloads show up here).</p>
  {:else}
    {#each jobs as j (j.seq)}
      <div class="row-line">
        <span>{j.payload.job}</span>
        <span class="dim">
          {j.payload.status ?? `${j.payload.pct ?? '?'}%`}
          {j.payload.error ? ` — ${j.payload.error}` : ''}
        </span>
      </div>
    {/each}
  {/if}
</section>

<style>
  h2 { font-size: 1.2rem; }
  h3 { margin-top: 0; font-size: 1rem; }
  .row-line {
    display: flex; justify-content: space-between; align-items: center;
    gap: 10px; padding: 7px 0; border-bottom: 1px solid var(--border); flex-wrap: wrap;
  }
  .row-actions { display: flex; gap: 6px; align-items: center; flex-wrap: wrap; }
  .form-grid { display: grid; gap: 8px; margin-top: 12px; }
  .form-grid input, .form-grid select, .form-grid textarea { width: 100%; }
  .row-line button { padding: 4px 10px; font-size: 0.8rem; }
  table { width: 100%; }
  select { background: var(--bg-raised); color: var(--text); border: 1px solid var(--border); border-radius: 8px; padding: 6px 8px; }
</style>
