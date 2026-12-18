<script>
  import { api } from './api.js';

  let { onSuccess } = $props();

  let username = $state('');
  let password = $state('');
  let repeat = $state('');
  let busy = $state(false);
  let error = $state('');

  const mismatch = $derived(repeat !== '' && password !== repeat);
  const ready = $derived(username.trim().length >= 3 && password.length >= 8 && !mismatch);

  async function submit() {
    busy = true;
    error = '';
    try {
      await api.createAdmin(username.trim(), password);
      // The Server signs this browser in as the account it just made, so the
      // wizard we are about to hand them is already theirs to finish.
      const me = await api.me();
      onSuccess(me);
    } catch (e) {
      error = e.message;
    } finally {
      busy = false;
    }
  }
</script>

<div class="first">
  <h1>✦ Kai-Story</h1>
  <p class="lead">Set up this Server</p>

  <form class="card" onsubmit={(e) => (e.preventDefault(), submit())}>
    <p class="dim">
      Nobody has an account here yet, and there is no default admin to sign in as —
      you create the first one now. It owns this machine: storage, models, pictures,
      and any account you invite afterwards.
    </p>

    <label>
      <span class="dim">Admin username</span>
      <input bind:value={username} autocomplete="username" autofocus />
      <span class="hint">3–63 characters: letters, digits, dots, dashes, underscores</span>
    </label>
    <label>
      <span class="dim">Password</span>
      <input type="password" bind:value={password} autocomplete="new-password" />
      <span class="hint">At least 8 characters</span>
    </label>
    <label>
      <span class="dim">Repeat it</span>
      <input type="password" bind:value={repeat} autocomplete="new-password" />
      {#if mismatch}<span class="error-text">These do not match.</span>{/if}
    </label>

    {#if error}<p class="error-text">{error}</p>{/if}

    <button class="primary" disabled={busy || !ready}>
      {busy ? 'Creating…' : 'Create admin account'}
    </button>
  </form>

  <p class="dim small">
    Choosing where your files live and connecting a model come next, in the wizard.
    There is no password reset for this account — write it down.
  </p>
</div>

<style>
  .first { max-width: 420px; margin: 8vh auto; padding: 0 16px; }
  h1 { text-align: center; margin-bottom: 2px; }
  .lead { text-align: center; margin-top: 0; }
  label { display: block; margin: 12px 0; }
  label span { display: block; font-size: 0.8rem; margin-bottom: 4px; }
  input { width: 100%; }
  .hint { font-size: 0.72rem; margin-top: 4px; }
  .small { font-size: 0.78rem; margin-top: 18px; }
</style>
