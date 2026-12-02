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
      note = 'Admin created. Sign out and back in, or continue as the current session.';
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
</script>

<h2>Setup wizard</h2>
<p class="dim">
  Steps 4–7 (AI, pictures, memory, play) arrive with M1/M4/M5.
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
  <h3>7 · Finish</h3>
  <button class="primary" onclick={finish} disabled={busy}>Mark setup complete</button>
</section>

<style>
  h2 { font-size: 1.2rem; }
  h3 { margin-top: 0; font-size: 1rem; }
  label { display: block; margin: 8px 0; }
  label span { display: block; font-size: 0.8rem; margin-bottom: 3px; }
  input { width: 100%; }
  table { margin-top: 10px; }
</style>
