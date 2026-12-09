const state = {
  items: [],
  orders: [],
  rooms: [],
  quantity: 1,
  chatBusy: false,
};

const $ = (selector) => document.querySelector(selector);
const $$ = (selector) => [...document.querySelectorAll(selector)];

function escapeHtml(value) {
  return String(value ?? '').replace(/[&<>'"]/g, (char) => ({
    '&': '&amp;', '<': '&lt;', '>': '&gt;', "'": '&#39;', '"': '&quot;',
  }[char]));
}

async function api(path, options = {}) {
  const response = await fetch(path, {
    headers: { 'Content-Type': 'application/json' },
    ...options,
  });
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || `Request failed (${response.status})`);
  return data;
}

let toastTimer;
function showToast(message) {
  const toast = $('#toast');
  toast.textContent = message;
  toast.classList.add('show');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => toast.classList.remove('show'), 3200);
}

function switchView(name) {
  $$('.view').forEach((view) => view.classList.toggle('active', view.id === `view-${name}`));
  $$('.nav-item').forEach((button) => button.classList.toggle('active', button.dataset.view === name));
  $('#page-label').textContent = ({ concierge: 'CONCIERGE', 'room-service': 'ROOM SERVICE', guide: 'HOTEL GUIDE' })[name];
  if (name === 'room-service') renderMenu();
}

function updateClock() {
  $('#local-time').textContent = `${new Intl.DateTimeFormat('en-GB', { hour: '2-digit', minute: '2-digit' }).format(new Date())} · LOCAL TIME`;
}

function applyState(payload) {
  state.items = payload.items || [];
  state.orders = payload.orders || [];
  if (payload.rooms) state.rooms = payload.rooms;
  renderMenu();
  renderOrderOptions();
  renderOrders();
}

function renderMenu() {
  const grid = $('#menu-grid');
  $('#menu-count').textContent = `${state.items.filter((item) => item.available).length} available items`;
  if (!state.items.length) {
    grid.innerHTML = '<div class="loading-card">No menu items available.</div>';
    return;
  }
  grid.innerHTML = state.items.map((item) => `
    <article class="menu-card ${item.available ? '' : 'unavailable'}">
      <div class="menu-card-top">
        <div class="menu-initial">${escapeHtml(item.name.charAt(0))}</div>
        <span class="stock-badge ${item.available ? '' : 'out'}">${item.available ? `${item.stock} in stock` : 'Unavailable'}</span>
      </div>
      <h3>${escapeHtml(item.name)}</h3>
      <p>${escapeHtml(item.item_id.replaceAll('_', ' '))}</p>
      <div class="menu-card-bottom">
        <span class="menu-price">$${item.price.toFixed(2)}</span>
        <button class="menu-select" data-item="${escapeHtml(item.item_id)}" ${item.available ? '' : 'disabled'}>${item.available ? 'Select' : 'Sold out'}</button>
      </div>
    </article>`).join('');

  $$('.menu-select').forEach((button) => button.addEventListener('click', () => {
    $('#order-item').value = button.dataset.item;
    updateTotal();
    $('#order-item').focus();
  }));
}

function renderOrderOptions() {
  const itemSelect = $('#order-item');
  const previousItem = itemSelect.value;
  itemSelect.innerHTML = state.items.map((item) => `
    <option value="${escapeHtml(item.item_id)}" ${item.available ? '' : 'disabled'}>
      ${escapeHtml(item.name)} · $${item.price.toFixed(2)}${item.available ? '' : ' (unavailable)'}
    </option>`).join('');
  if (state.items.some((item) => item.item_id === previousItem && item.available)) {
    itemSelect.value = previousItem;
  } else {
    const firstAvailable = state.items.find((item) => item.available);
    if (firstAvailable) itemSelect.value = firstAvailable.item_id;
  }

  const roomOptions = state.rooms.map((room) => `<option value="${escapeHtml(room)}">Room ${escapeHtml(room)}</option>`).join('');
  const guestRoom = $('#guest-room').value || '204';
  $('#guest-room').innerHTML = roomOptions;
  $('#guest-room').value = state.rooms.includes(guestRoom) ? guestRoom : '204';
  $('#order-room').innerHTML = roomOptions;
  $('#order-room').value = $('#guest-room').value;
  updateTotal();
}

function renderOrders() {
  const list = $('#orders-list');
  if (!state.orders.length) {
    list.innerHTML = '<p class="empty-state">No orders in this demo yet.</p>';
    return;
  }
  list.innerHTML = state.orders.slice(0, 4).map((order) => {
    const item = state.items.find((entry) => entry.item_id === order.item_id);
    return `<div class="order-history-item">
      <div><strong>${escapeHtml(order.order_id)} · Room ${escapeHtml(order.room_number)}</strong>
      <span>${order.quantity} × ${escapeHtml(item?.name || order.item_id)}</span></div>
      <b>$${Number(order.total).toFixed(2)}</b>
    </div>`;
  }).join('');
}

function updateTotal() {
  const item = state.items.find((entry) => entry.item_id === $('#order-item').value);
  $('#order-quantity').textContent = state.quantity;
  $('#order-total').textContent = `$${((item?.price || 0) * state.quantity).toFixed(2)}`;
}

function addMessage(role, text, sources = []) {
  const container = $('#chat-messages');
  const message = document.createElement('div');
  message.className = `message ${role === 'user' ? 'user-message' : 'assistant-message'}`;
  const avatar = role === 'user' ? '' : '<div class="message-avatar">A</div>';
  const sourceHtml = sources.length ? `<div class="message-sources">Sources: ${sources.map(escapeHtml).join(' · ')}</div>` : '';
  message.innerHTML = `${avatar}<div class="message-body"><p>${escapeHtml(text)}</p><span class="message-time">${role === 'user' ? 'YOU' : 'CONCIERGE'}</span>${sourceHtml}</div>`;
  container.appendChild(message);
  container.scrollTop = container.scrollHeight;
  return message;
}

function addTyping() {
  const container = $('#chat-messages');
  const typing = document.createElement('div');
  typing.className = 'message assistant-message typing';
  typing.id = 'typing-indicator';
  typing.innerHTML = '<div class="message-avatar">A</div><div class="message-body"><p><i></i><i></i><i></i></p></div>';
  container.appendChild(typing);
  container.scrollTop = container.scrollHeight;
}

async function sendPrompt(prompt) {
  const message = String(prompt || '').trim();
  if (!message || state.chatBusy) return null;
  switchView('concierge');
  state.chatBusy = true;
  $('#send-button').disabled = true;
  addMessage('user', message);
  $('#chat-input').value = '';
  addTyping();
  try {
    const data = await api('/api/chat', { method: 'POST', body: JSON.stringify({ message }) });
    $('#typing-indicator')?.remove();
    addMessage('assistant', data.reply, data.sources || []);
    if (data.menu) applyState(data.menu);
    return data;
  } catch (error) {
    $('#typing-indicator')?.remove();
    addMessage('assistant', `The local service could not answer: ${error.message}`);
    return null;
  } finally {
    state.chatBusy = false;
    $('#send-button').disabled = false;
    $('#chat-input').focus();
  }
}

async function placeOrder() {
  const button = $('#place-order');
  const resultBox = $('#order-result');
  button.disabled = true;
  resultBox.hidden = true;
  try {
    const data = await api('/api/order', {
      method: 'POST',
      body: JSON.stringify({
        room_number: $('#order-room').value,
        item_id: $('#order-item').value,
        quantity: state.quantity,
      }),
    });
    const result = data.result;
    applyState(data.menu);
    resultBox.hidden = false;
    if (result.status === 'SIMULATED') {
      resultBox.className = 'order-result success';
      resultBox.innerHTML = `<strong>${escapeHtml(result.order_id)} · SIMULATED</strong>Room ${escapeHtml(result.room_number)} · ${result.quantity} item(s)<br>Total: $${result.total.toFixed(2)}`;
      showToast(`${result.order_id} confirmed. Stock has been updated.`);
      state.quantity = 1;
      updateTotal();
    } else {
      resultBox.className = 'order-result error';
      resultBox.innerHTML = `<strong>${escapeHtml(result.code || 'ORDER REJECTED')}</strong>${escapeHtml(result.message)}<br>No stock or order data was changed.`;
      showToast('Order rejected — no side effects.');
    }
  } catch (error) {
    resultBox.hidden = false;
    resultBox.className = 'order-result error';
    resultBox.textContent = error.message;
  } finally {
    button.disabled = false;
  }
}

async function resetBaseline() {
  if (!window.confirm('Reset all simulated orders and restore the original stock?')) return;
  try {
    const data = await api('/api/reset', { method: 'POST', body: '{}' });
    applyState(data.menu);
    $('#order-result').hidden = true;
    state.quantity = 1;
    updateTotal();
    showToast('Demo baseline restored. All simulated orders cleared.');
  } catch (error) {
    showToast(error.message);
  }
}

async function loadBootstrap() {
  try {
    applyState(await api('/api/bootstrap'));
  } catch (error) {
    $('#menu-grid').innerHTML = `<div class="loading-card">Unable to load local services: ${escapeHtml(error.message)}</div>`;
    showToast('Unable to connect to the local hotel services.');
  }
}

$$('.nav-item').forEach((button) => button.addEventListener('click', () => switchView(button.dataset.view)));
$$('[data-view-target]').forEach((button) => button.addEventListener('click', () => switchView(button.dataset.viewTarget)));
$$('[data-prompt]').forEach((button) => button.addEventListener('click', () => sendPrompt(button.dataset.prompt)));
$('#chat-form').addEventListener('submit', (event) => {
  event.preventDefault();
  sendPrompt($('#chat-input').value);
});
$('#guest-room').addEventListener('change', () => { $('#order-room').value = $('#guest-room').value; });
$('#order-room').addEventListener('change', () => { $('#guest-room').value = $('#order-room').value; });
$('#order-item').addEventListener('change', updateTotal);
$('#qty-minus').addEventListener('click', () => { state.quantity = Math.max(1, state.quantity - 1); updateTotal(); });
$('#qty-plus').addEventListener('click', () => { state.quantity = Math.min(99, state.quantity + 1); updateTotal(); });
$('#place-order').addEventListener('click', placeOrder);
$('#reset-baseline').addEventListener('click', resetBaseline);
$('#weather-button').addEventListener('click', async () => {
  const data = await sendPrompt('What is the weather like right now?');
  if (data && !data.error && data.sources.includes('Open-Meteo')) {
    $('#weather-content').innerHTML = `<strong>Current conditions</strong><p>${escapeHtml(data.reply)}</p>`;
  } else if (data) {
    $('#weather-content').innerHTML = `<strong>Weather unavailable</strong><p>${escapeHtml(data.reply)}</p>`;
  }
});

updateClock();
setInterval(updateClock, 30000);
loadBootstrap();
