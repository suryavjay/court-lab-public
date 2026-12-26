'use strict';

const main = document.querySelector('main');
const theme = document.querySelector('#theme');
const nav = [...document.querySelectorAll('[data-tab]')];
const pct = n => (100 * n).toFixed(1) + '%';
const signed = n => (n > 0 ? '+' : '') + n.toFixed(1);
const usd = new Intl.NumberFormat('en-US', {style: 'currency', currency: 'USD'});
const time = new Intl.DateTimeFormat('en-US', {hour: 'numeric', minute: '2-digit'});
const day = new Intl.DateTimeFormat('en-US', {month: 'short', day: 'numeric'});
const rest = days => days === 0 ? 'Back-to-back' : days === 1 ? '1 day' : Number(days) + ' days';
const colors = ['#117b67', '#9d4aa6', '#ae5316', '#2464bc', '#bc3d56', '#3f6984', '#6945b4', '#197d96'];
const escapeText = value => String(value).replace(/[&<>"']/g, c =>
  ({'&':'&amp;', '<':'&lt;', '>':'&gt;', '"':'&quot;', "'":'&#39;'}[c]));

function dark(enabled) {
  document.documentElement.dataset.theme = enabled ? 'dark' : 'light';
  theme.setAttribute('aria-pressed', String(enabled));
}

try { dark(localStorage.getItem('sample-theme') === 'dark'); } catch {}
theme.onclick = () => {
  dark(theme.getAttribute('aria-pressed') !== 'true');
  try { localStorage.setItem('sample-theme', document.documentElement.dataset.theme); } catch {}
};

let data, teams, paper, lab, strategy = 0;

function badge(team) {
  return `<span class="badge" style="background:${team.color}">${escapeText(team.abbr)}</span>`;
}

function heading(title, text) {
  return `<h1>${title}</h1><p class="intro">${text}</p>`;
}

function split(away, home, p) {
  const left = (100 * (1 - p)).toFixed(1);
  return `<div class="split">
    <div><span>${escapeText(away.abbr)} <b>${left}%</b></span>
      <span><b>${pct(p)}</b> ${escapeText(home.abbr)}</span></div>
    <div class="bar" aria-hidden="true" style="background:${home.color}">
      <span style="background:${away.color};width:${left}%"></span>
    </div>
  </div>`;
}

function fixture(game, index) {
  const home = teams.get(game.home), away = teams.get(game.away);
  const tipoff = new Date(game.start_time);
  let when = `${time.format(tipoff)}<small>${day.format(tipoff)}</small>`;
  if (game.status === 'final') when = 'Final';
  if (game.status === 'live') {
    when = `<span class="period">Q${Number(game.period)} · ${escapeText(game.clock)}</span>`;
  }
  const side = (team, score) => `<span class="team">${badge(team)}
    <span class="name">${escapeText(team.name)}<small>${Number(team.wins)}–${Number(team.losses)}</small></span>
    ${score == null ? '' : `<b>${Number(score)}</b>`}</span>`;
  return `<details>
    <summary>
      <span class="time">${when}</span>
      ${side(away, game.away_score)}${side(home, game.home_score)}
      ${split(away, home, game.p)}<span class="chevron" aria-hidden="true"></span>
    </summary>
    <div class="context">
      <div>Rest before tipoff
        <small>${escapeText(away.abbr)} · ${rest(game.away_rest)} &nbsp; / &nbsp; ${escapeText(home.abbr)} · ${rest(game.home_rest)}</small>
      </div>
      <button data-game="${index}">Explore in Matchup Lab →</button>
    </div>
  </details>`;
}

function slate() {
  const asOf = new Date(data.as_of).toLocaleString('en-US', {
    month: 'short', day: 'numeric', year: 'numeric', hour: 'numeric', minute: '2-digit', timeZoneName: 'short'
  });
  main.innerHTML = heading('Game slate', `Sample snapshot · ${asOf} · Pregame probabilities`) +
    `<div class="board">
      <div class="columns"><span>Status</span><span>Away</span><span>Home</span><span>Win probability</span></div>
      ${data.games.map(fixture).join('')}
    </div>`;
  for (const button of main.querySelectorAll('[data-game]')) {
    button.onclick = () => {
      lab = {...data.games[button.dataset.game]};
      location.hash = 'lab';
    };
  }
}

function labSide(side, other) {
  const options = data.teams.map(t => `<option value="${escapeText(t.id)}"
    ${lab[side] === t.id ? 'selected' : ''} ${lab[other] === t.id ? 'disabled' : ''}>
    ${escapeText(t.name)}</option>`).join('');
  const days = Number(lab[side + '_rest']);
  return `<div class="side">
    <label>${side === 'home' ? 'Home' : 'Away'} team
      <select id="${side}">${options}</select>
    </label>
    <label>Rest <output for="${side}_rest">${rest(days)}</output>
      <input type="range" min="0" max="5" id="${side}_rest" value="${days}">
    </label>
  </div>`;
}

function matchups() {
  main.innerHTML = heading('Matchup Lab', 'Change the matchup or rest days to rerun the sample model.') +
    `<div class="board lab">
      <div id="prediction" aria-live="polite"></div>
      <div class="controls">${labSide('away','home')}${labSide('home','away')}</div>
      <div class="actions"><button id="swap">Swap sides</button><button id="reset">Reset rest</button></div>
    </div>`;
  function update() {
    const home = teams.get(lab.home), away = teams.get(lab.away);
    const x = CourtMath.features(home, away, lab.home_rest, lab.away_rest);
    const p = CourtMath.predict(x, data.coefficients);
    document.querySelector('#prediction').innerHTML = split(away, home, p);
  }
  for (const slider of main.querySelectorAll('input')) {
    slider.oninput = () => {
      lab[slider.id] = slider.valueAsNumber;
      slider.previousElementSibling.value = rest(slider.valueAsNumber);
      update();
    };
  }
  for (const select of main.querySelectorAll('select')) {
    select.onchange = () => {
      lab[select.id] = select.value;
      for (const item of main.querySelectorAll('select')) {
        const opponent = item.id === 'home' ? lab.away : lab.home;
        for (const option of item.options) option.disabled = option.value === opponent;
      }
      update();
    };
  }
  document.querySelector('#swap').onclick = () => {
    [lab.away,lab.home] = [lab.home,lab.away];
    [lab.away_rest,lab.home_rest] = [lab.home_rest,lab.away_rest];
    matchups();
    document.querySelector('#swap').focus();
  };
  document.querySelector('#reset').onclick = () => {
    lab.home_rest = lab.away_rest = 1;
    matchups();
    document.querySelector('#reset').focus();
  };
  update();
}

function table(labels, rows) {
  return `<div class="board scroll" tabindex="0" role="region" aria-label="Scrollable results"><table>
    <thead><tr>${labels.map(l => `<th scope="col">${l}</th>`).join('')}</tr></thead>
    <tbody>${rows.map(row => `<tr>${row.map(v => `<td>${v}</td>`).join('')}</tr>`).join('')}</tbody>
  </table></div>`;
}

function ratings() {
  const ordered = [...data.teams].sort((a,b) => b.elo - a.elo);
  main.innerHTML = heading('Team ratings', 'The sample standings before this slate, ranked by Elo.') +
    table(['Team','Record','Elo','Recent net','Season net'], ordered.map(t => [
      `<span class="team">${badge(teams.get(t.id))} ${escapeText(t.name)}</span>`,
      `${Number(t.wins)}–${Number(t.losses)}`, Math.round(t.elo), signed(t.recent_net), signed(t.season_net)
    ]));
}

function model() {
  const bins = Array.from({length:5}, () => ({sum:0, wins:0, count:0}));
  let picks = 0, squared = 0;
  for (const game of data.history) {
    const won = Number(game.home_score > game.away_score);
    picks += Number(Number(game.p >= 0.5) === won);
    squared += (game.p - won) ** 2;
    const bin = bins[Math.min(4, Math.floor(game.p * 5))];
    bin.sum += game.p;
    bin.wins += won;
    bin.count++;
  }
  main.innerHTML = heading('Model check', 'These examples use fixed coefficients and fictional results. They illustrate how to score forecasts.') +
    `<h2>${picks} correct picks in ${data.history.length} games</h2>
     <p>Brier score · ${(squared / data.history.length).toFixed(3)}. Smaller means the forecasts were closer to the outcomes.</p>` +
    table(['Home win chance','Games','Mean forecast','Home wins'], bins.map((bin, i) => [
      `${20*i}–${20*(i+1)}%`, bin.count, bin.count ? pct(bin.sum / bin.count) : 'N/A',
      bin.count ? pct(bin.wins / bin.count) : 'N/A'
    ]));
}

function trades() {
  const s = paper.strategies[strategy];
  const options = paper.strategies.map((item, i) =>
    `<button data-strategy="${i}" aria-pressed="${strategy === i}">${Number(item.threshold)} pp</button>`).join('');
  main.innerHTML = heading('Paper trading', 'Pick a minimum gap in percentage points between the forecast and the simulated market midpoint.') +
    `<div class="actions" role="group" aria-label="Minimum gap">${options}</div>
     <h2>${usd.format(s.net_pnl)} net · ${Number(s.wins)} won, ${Number(s.losses)} lost, ${Number(s.open)} open</h2>
     <p>Settled trades include ${usd.format(s.spread_cost)} in spread costs and ${usd.format(s.fees)} in fees. Open trades are excluded from profit.</p>` +
    table(['Team','Model','Midpoint','Ask','Fee','Net'], s.trades.map(t => [
      `<span class="team">${badge(teams.get(t.team))} ${escapeText(teams.get(t.team).name)}</span>`,
      pct(t.model_p), pct(t.midpoint), usd.format(t.ask), usd.format(t.fee),
      t.net_pnl == null ? 'Open' : usd.format(t.net_pnl)
    ]));
  for (const button of main.querySelectorAll('[data-strategy]')) {
    button.onclick = () => {
      strategy = Number(button.dataset.strategy);
      trades();
      main.querySelector('[aria-pressed="true"]').focus();
    };
  }
}

function render() {
  const views = {today:slate, lab:matchups, teams:ratings, model, paper:trades};
  const hash = location.hash.slice(1);
  const active = Object.hasOwn(views, hash) ? hash : 'today';
  for (const tab of nav) {
    if (tab.dataset.tab === active) tab.setAttribute('aria-current', 'page');
    else tab.removeAttribute('aria-current');
  }
  views[active]();
  main.focus({preventScroll:true});
  window.scrollTo(0, 0);
}

async function load(path) {
  const result = await fetch(path);
  if (!result.ok) throw new Error('Missing sample file');
  return result.json();
}

async function start() {
  [data, paper] = await Promise.all([load('data.json'), load('paper_trading.json')]);
  if (data.synthetic !== true || paper.synthetic !== true) throw new Error('Expected a synthetic sample');
  teams = new Map(data.teams.map((team, i) => [team.id, {...team, color:colors[i % colors.length]}]));
  lab = {...data.games[0]};
  render();
  window.addEventListener('hashchange', render);
}

start().catch(() => {
  main.textContent = 'Could not load the demo. Serve the web folder over HTTP and check that both sample files are present.';
});
