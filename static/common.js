// Map a 0..10 score to a colour (red -> amber -> green).
function scoreColor(s){
  const h = Math.max(0, Math.min(10, s)) / 10 * 125; // 0=red, 125=green
  return `hsl(${h.toFixed(0)}, 72%, 56%)`;
}

// Render the circular score gauge.
function renderGauge(el, numEl, score){
  el.style.setProperty('--v', (score/10*100).toFixed(1));
  el.style.setProperty('--c', scoreColor(score));
  numEl.textContent = score.toFixed(1);
  numEl.style.color = scoreColor(score);
}

// ---- admin token + fetch -------------------------------------------------
const TOKEN_KEY = 'photo_rater_admin_token';
function getToken(){ return localStorage.getItem(TOKEN_KEY) || ''; }
function setToken(t){ localStorage.setItem(TOKEN_KEY, t); }

async function adminFetch(path, opts={}){
  opts.headers = Object.assign({}, opts.headers, {'X-Admin-Token': getToken()});
  const r = await fetch(path, opts);
  if(r.status === 401){ throw new Error('unauthorized'); }
  return r;
}
