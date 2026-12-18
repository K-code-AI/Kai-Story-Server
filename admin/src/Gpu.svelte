<script>
  import { onMount, onDestroy } from 'svelte';
  import { api } from './api.js';

  // One card, two appetites. Everything on this page comes from the scheduler's
  // own snapshot, so what the admin reads is what the gate is doing — not a
  // second opinion assembled from the AI page and the Images page.
  let snap = $state(null);
  let error = $state('');
  let busy = $state(false);
  let timer;

  onMount(() => {
    refresh();
    timer = setInterval(refresh, 3000);
  });
  onDestroy(() => clearInterval(timer));

  async function refresh() {
    try {
      snap = await api.gpu();
      if (!basaltTouched && snap?.basalt) basaltUrl = snap.basalt.url ?? '';
      error = '';
    } catch (e) {
      error = e.message;
    }
  }

  async function choose(id) {
    busy = true;
    try {
      snap = await api.setGpuPolicy(id);
      error = '';
    } catch (e) {
      error = e.message;
    } finally {
      busy = false;
    }
  }

  let basaltUrl = '';
  let basaltTouched = false;
  async function saveBasalt() {
    busy = true;
    try {
      snap = await api.setGpuPolicy(snap.policy, basaltUrl);
      error = '';
    } catch (e) {
      error = e.message;
    } finally {
      busy = false;
    }
  }

  const gib = (mib) => (mib == null ? '?' : `${(mib / 1024).toFixed(1)} GB`);

  const used = $derived(snap?.vram?.used_mib ?? null);
  const total = $derived(snap?.vram?.total_mib ?? null);
  const pct = $derived(used != null && total ? Math.max(0, Math.min(100, (used / total) * 100)) : null);

  // "4 GB free" from a stopped engine and "4 GB free" from the driver are not
  // the same sentence, so the page says who told it.
  const sourceLine = $derived(
    snap?.vram?.source === 'comfyui'
      ? 'ComfyUI answered — this is what the image engine has left to allocate.'
      : snap?.vram?.source === 'nvidia-smi'
        ? 'The driver answered — no image engine is running to be asked.'
        : 'Nothing answered, so the card is unknown rather than empty.'
  );

  const ago = (at) => {
    const s = Math.max(0, Math.round(Date.now() / 1000 - at));
    if (s < 60) return `${s}s ago`;
    if (s < 3600) return `${Math.round(s / 60)}m ago`;
    return `${Math.round(s / 3600)}h ago`;
  };
</script>

<h2>GPU</h2>
<p class="dim">
  A story turn and a picture want the same memory. This is who holds the card, who is waiting,
  and what the server is allowed to throw off it for a render.
</p>
{#if error}<p class="error-text">{error}</p>{/if}
{#if !snap}
  <p class="dim">Reading the gate…</p>
{:else}
  <section class="card">
    <h3>The card</h3>
    {#if total == null}
      <p class="dim">{sourceLine}</p>
    {:else}
      <div class="bar">
        <div class="fill" style="width:{pct ?? 0}%"></div>
      </div>
      <p class="dim">
        {snap.vram.name || 'a GPU'} · {gib(used)} of {gib(total)} in use · {gib(snap.vram.free_mib)} free
      </p>
      <p class="dim">{sourceLine}</p>
    {/if}
  </section>

  <section class="card">
    <h3>Who gets the card</h3>
    {#each snap.policies as p (p.id)}
      <label class="policy" class:active={snap.policy === p.id}>
        <input
          type="radio"
          name="policy"
          value={p.id}
          checked={snap.policy === p.id}
          disabled={busy}
          onchange={() => choose(p.id)}
        />
        <span>
          <strong>{p.id}</strong>
          <span class="dim">{p.note}</span>
        </span>
      </label>
    {/each}
    <p class="dim">{snap.policy_note}</p>
  </section>

  <section class="card">
    <h3>Chat-engine handoff</h3>
    <p class="dim">
      Before each picture the chat engine sleeps and wakes after — the same
      handoff the render scripts use, so one card serves both. An empty address
      switches it off.
    </p>
    <div class="row-line">
      <input bind:value={basaltUrl} placeholder="http://127.0.0.1:8080" />
      <button onclick={saveBasalt} disabled={busy}>Save</button>
    </div>
  </section>

  <section class="card">
    <h3>Right now</h3>
    <div class="row-line">
      <span>Story turns generating</span>
      <strong>{snap.gate.story_turns}</strong>
    </div>
    <div class="row-line">
      <span>Pictures rendering</span>
      <strong>{snap.gate.renders}</strong>
    </div>
    <div class="row-line">
      <span>Waiting for the card</span>
      <strong>{snap.gate.waiting}</strong>
    </div>
    <div class="row-line">
      <span>Taken off the card</span>
      <strong>{snap.gate.parked ?? 'nobody'}</strong>
    </div>
    {#if snap.gate.parked_reason}
      <p class="dim">{snap.gate.parked_reason}</p>
    {/if}
  </section>

  <section class="card">
    <h3>Models</h3>
    <div class="row-line">
      <span>
        <strong>{snap.llm.instance ?? 'no managed story model'}</strong>
        <span class="dim"> · {snap.llm.model_ref ?? snap.llm.why}</span>
      </span>
      <span class="dim">{snap.llm.state}</span>
    </div>
    {#if snap.llm.reload_seconds != null}
      <p class="dim">
        Last reload took {snap.llm.reload_seconds}s. A turn that arrives while the model is off the
        card waits that long, and says so on screen instead of spinning quietly.
      </p>
    {/if}
    <div class="row-line">
      <span>
        <strong>{snap.embeddings.instance ?? 'no embedding model'}</strong>
        <span class="dim"> · {snap.embeddings.note}</span>
      </span>
      <span class="dim">{snap.embeddings.resident ? 'resident' : snap.embeddings.state ?? 'stopped'}</span>
    </div>
  </section>

  <section class="card">
    <h3>Recently</h3>
    {#if snap.recent.length === 0}
      <p class="dim">Nothing has needed the card yet.</p>
    {:else}
      {#each snap.recent as e (e.at + e.kind)}
        <div class="row-line">
          <span>{e.text}</span>
          <span class="dim">{ago(e.at)}</span>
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
  .bar {
    height: 10px; border-radius: 6px; background: var(--bg-raised);
    border: 1px solid var(--border); overflow: hidden; margin-bottom: 8px;
  }
  .fill { height: 100%; background: var(--accent, #7aa2f7); }
  .policy {
    display: flex; gap: 10px; align-items: flex-start; padding: 8px 0;
    border-bottom: 1px solid var(--border); cursor: pointer;
  }
  .policy span { display: flex; flex-direction: column; gap: 2px; }
  .policy.active strong { color: var(--accent, #7aa2f7); }
</style>
