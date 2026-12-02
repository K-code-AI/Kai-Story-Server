<script>
  import { onMount } from 'svelte';
  import { api } from './api.js';

  let users = $state([]);
  let error = $state('');
  let form = $state({ username: '', password: '', role: 'player' });
  let creating = $state(false);

  async function load() {
    try {
      users = await api.users();
    } catch (e) {
      error = e.message;
    }
  }
  onMount(load);

  async function create() {
    creating = true;
    error = '';
    try {
      await api.createUser({ ...form });
      form = { username: '', password: '', role: 'player' };
      await load();
    } catch (e) {
      error = e.message;
    } finally {
      creating = false;
    }
  }

  async function disable(u) {
    if (!confirm(`Disable ${u.username}? They will be signed out everywhere.`)) return;
    error = '';
    try {
      await api.disableUser(u.id);
      await load();
    } catch (e) {
      error = e.message;
    }
  }
</script>

<h2>Users</h2>

<div class="card">
  <form onsubmit={(e) => (e.preventDefault(), create())} class="row">
    <input placeholder="username" bind:value={form.username} />
    <input placeholder="password" type="password" bind:value={form.password} />
    <select bind:value={form.role}>
      <option value="player">player</option>
      <option value="admin">admin</option>
    </select>
    <button class="primary" disabled={creating || !form.username || form.password.length < 8}>
      Add user
    </button>
  </form>
</div>

{#if error}<p class="error-text">{error}</p>{/if}

<table>
  <thead>
    <tr><th>ID</th><th>Username</th><th>Role</th><th>Status</th><th></th></tr>
  </thead>
  <tbody>
    {#each users as u (u.id)}
      <tr>
        <td>{u.id}</td>
        <td>{u.username}</td>
        <td>{u.role}</td>
        <td class={u.disabled ? 'status-fail' : 'status-ok'}>{u.disabled ? 'disabled' : 'active'}</td>
        <td>
          {#if !u.disabled}
            <button onclick={() => disable(u)}>Disable</button>
          {/if}
        </td>
      </tr>
    {/each}
  </tbody>
</table>

<style>
  h2 { font-size: 1.2rem; }
  form.row input { flex: 1; min-width: 120px; }
</style>
