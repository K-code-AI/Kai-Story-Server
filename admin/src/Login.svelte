<script>
  import { api } from './api.js';

  let { onSuccess } = $props();

  let username = $state('');
  let password = $state('');
  let busy = $state(false);
  let error = $state('');

  async function submit() {
    busy = true;
    error = '';
    try {
      const res = await api.login(username, password);
      const me = await api.me();
      onSuccess(me);
    } catch (e) {
      error = e.message;
    } finally {
      busy = false;
    }
  }
</script>

<div class="login">
  <h1>✦ Kai-Story Admin</h1>
  <form class="card" onsubmit={(e) => (e.preventDefault(), submit())}>
    <label>
      <span class="dim">Username</span>
      <input bind:value={username} autocomplete="username" />
    </label>
    <label>
      <span class="dim">Password</span>
      <input type="password" bind:value={password} autocomplete="current-password" />
    </label>
    {#if error}<p class="error-text">{error}</p>{/if}
    <button class="primary" disabled={busy || !username || !password}>
      {busy ? 'Signing in…' : 'Sign in'}
    </button>
  </form>
</div>

<style>
  .login { max-width: 380px; margin: 12vh auto; padding: 0 16px; }
  h1 { text-align: center; }
  label { display: block; margin: 10px 0; }
  label span { display: block; font-size: 0.8rem; margin-bottom: 4px; }
  input { width: 100%; }
</style>
