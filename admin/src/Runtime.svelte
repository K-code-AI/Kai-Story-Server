<script>
  import { onMount, onDestroy } from 'svelte';
  import { api } from './api.js';

  // The llama.cpp side of the house: the binary that serves the embedding
  // model, and every managed instance. The setup page's memory step fails
  // here when the runtime is missing, so this is where that is fixed.
  let snap = $state(null);
  let error = $state('');
  let busy = $state(false);
  let binPath = $state('');

  let timer;

  onMount(() => {
    refresh();
    timer = setInterval(refresh, 3000);  // an instance in "starting" must
  });                                    // become "ready" on its own screen
  onDestroy(() => clearInterval(timer));

  async function refresh() {
    try {
      snap = await api.llamacpp();
      if (snap?.binary?.path) binPath = snap.binary.path;
      error = '';
    } catch (e) {
      error = e.message;
    }
  }

  async function install() {
    busy = true;
    error = '';
    try {
      await api.installLlama();
      await refresh();
    } catch (e) {
      error = e.message;
    } finally {
      busy = false;
    }
  }

  async function point() {
    busy = true;
    error = '';
    try {
      await api.setLlamaBinary(binPath.trim());
      await refresh();
    } catch (e) {
      error = e.message;
    } finally {
      busy = false;
    }
  }

  async function act(id, fn) {
    busy = true;
    error = '';
    try {
      await fn(id);
      await refresh();
    } catch (e) {
      error = e.message;
    } finally {
      busy = false;
    }
  }
</script>

<h2>Runtime</h2>
<p class="dim">
  llama.cpp serves the embedding model that memory retrieval runs on. This page is where the runtime
  gets installed, pointed at, and its instances managed.
</p>
{#if error}<p class="error-text">{error}</p>{/if}
{#if !snap}
  <p class="dim">Reading the runtime…</p>
{:else}
  <section class="card">
    <h3>llama.cpp runtime</h3>
    {#if snap.binary.installed}
      <p class="ok-text">Installed — <code>{snap.binary.path}</code></p>
    {:else}
      <p class="error-text">Not installed. The embedding model cannot start without it.</p>
      <button class="primary" onclick={install} disabled={busy}>Install llama.cpp</button>
      <p class="dim small">
        Fetches the latest prebuilt Linux x64 release and registers its llama-server.
      </p>
    {/if}
    <label>
      <span class="dim">…or point at an existing llama-server binary</span>
      <input bind:value={binPath} placeholder="/path/to/llama-server" />
    </label>
    <button onclick={point} disabled={busy || !binPath.trim()}>Use this binary</button>
  </section>

  <section class="card">
    <h3>Instances</h3>
    {#if snap.instances.length === 0}
      <p class="dim">
        None yet. The embedding model gets one automatically when you download it from Setup.
      </p>
    {:else}
      {#each snap.instances as i (i.id)}
        <div class="row-line">
          <span>
            <strong>{i.name}</strong>
            <span class="dim"> · :{i.port} · {i.model_ref}</span>
            {#if i.last_error}<br /><span class="error-text small">{i.last_error}</span>{/if}
          </span>
          <span class="dim">{i.state}</span>
          <span class="btns">
            {#if i.state === 'ready' || i.state === 'starting'}
              <button onclick={() => act(i.id, api.stopInstance)} disabled={busy}>Stop</button>
            {:else}
              <button onclick={() => act(i.id, api.startInstance)} disabled={busy}>Start</button>
            {/if}
            <button onclick={() => act(i.id, api.deleteInstance)} disabled={busy}>Delete</button>
          </span>
        </div>
      {/each}
    {/if}
  </section>
{/if}

<style>
  h2 { font-size: 1.2rem; }
  h3 { margin-top: 0; font-size: 1rem; }
  .row-line {
    display: flex; justify-content: space-between; align-items: baseline;
    gap: 10px; padding: 7px 0; border-bottom: 1px solid var(--border); flex-wrap: wrap;
  }
  .row-line span.row-line { border-bottom: none; padding: 0; }
  .btns { display: flex; gap: 6px; }
  label { display: flex; flex-direction: column; gap: 4px; margin: 8px 0; }
</style>