<script>
  import './app.css';
  import { onMount } from 'svelte';
  import { api } from './api.js';
  import Login from './Login.svelte';
  import FirstRun from './FirstRun.svelte';
  import Users from './Users.svelte';
  import Setup from './Setup.svelte';
  import Ai from './Ai.svelte';
  import Library from './Library.svelte';
  import Storage from './Storage.svelte';
  import Images from './Images.svelte';
  import Gpu from './Gpu.svelte';
  import Runtime from './Runtime.svelte';

  let view = 'boot'; // boot | first-run | login | app
  let page = 'setup'; // setup | ai | gpu | images | library | storage | users
  let user = null;
  let setupComplete = true;

  onMount(async () => {
    // `has_users` decides which door this is. A Server with nobody in it has no
    // credentials to lose — it has an account to invent, and a sign-in form is
    // an invitation to go hunt for a password that was never issued.
    let hasUsers = true;
    try {
      const info = await api.info();
      setupComplete = info.setup_complete;
      hasUsers = info.has_users;
    } catch {
      /* unreachable: sign-in is as good an answer as any */
    }
    try {
      user = await api.me();
      view = 'app';
    } catch {
      view = hasUsers ? 'login' : 'first-run';
    }
  });

  function onLoggedIn(u) {
    user = u;
    view = 'app';
  }

  async function signOut() {
    try {
      await api.logout();
    } catch {
      /* ignore */
    }
    user = null;
    view = 'login';
  }
</script>

{#if view === 'boot'}
  <div class="wrap"><p class="dim">Loading…</p></div>
{:else if view === 'first-run'}
  <FirstRun onSuccess={onLoggedIn} />
{:else if view === 'login'}
  <Login onSuccess={onLoggedIn} />
{:else}
  <header class="bar">
    <strong>✦ Kai-Story Admin</strong>
    <nav>
      <button class:active={page === 'setup'} on:click={() => (page = 'setup')}>Setup</button>
      <button class:active={page === 'ai'} on:click={() => (page = 'ai')}>AI</button>
      <button class:active={page === 'images'} on:click={() => (page = 'images')}>Images</button>
      <button class:active={page === 'gpu'} on:click={() => (page = 'gpu')}>GPU</button>
      <button class:active={page === 'runtime'} on:click={() => (page = 'runtime')}>Runtime</button>
      <button class:active={page === 'library'} on:click={() => (page = 'library')}>Models</button>
      <button class:active={page === 'storage'} on:click={() => (page = 'storage')}>Storage</button>
      <button class:active={page === 'users'} on:click={() => (page = 'users')}>Users</button>
    </nav>
    <span class="dim">{user?.username}</span>
    <button on:click={signOut}>Sign out</button>
  </header>
  <main class="wrap">
    {#if page === 'setup'}
      <Setup {setupComplete} />
    {:else if page === 'ai'}
      <Ai />
    {:else if page === 'images'}
      <Images />
    {:else if page === 'gpu'}
      <Gpu />
    {:else if page === 'runtime'}
      <Runtime />
    {:else if page === 'library'}
      <Library />
    {:else if page === 'storage'}
      <Storage />
    {:else}
      <Users />
    {/if}
  </main>
{/if}

<style>
  .wrap { max-width: 760px; margin: 0 auto; padding: 20px 16px; }
  .bar {
    display: flex; align-items: center; gap: 14px;
    border-bottom: 1px solid var(--border); padding: 12px 18px;
    flex-wrap: wrap;
  }
  .bar nav { display: flex; gap: 6px; }
  .bar button {
    background: transparent; border: 1px solid transparent; color: var(--text-dim);
    border-radius: 8px; padding: 6px 12px;
  }
  .bar button.active { color: var(--text); background: var(--bg-raised); border-color: var(--border); }
  .bar > :last-child { margin-left: auto; }
</style>
