'use strict';

const { test } = require('node:test');
const assert = require('node:assert/strict');
const data = require('../web/data.json');
const paper = require('../web/paper_trading.json');
require('../web/math.js');

const teams = new Map(data.teams.map(t => [t.id, t]));
const close = (a, b) => assert.ok(Math.abs(a - b) < 1e-10, `${a} differs from ${b}`);

test('Browser predictions reproduce the sample forecasts from Python', () => {
  assert.equal(data.synthetic, true);
  for (const game of [...data.history, ...data.games]) {
    close(CourtMath.predict(game.x, data.coefficients), game.p);
  }
  for (const game of data.games) {
    const x = CourtMath.features(teams.get(game.home), teams.get(game.away),
      game.home_rest, game.away_rest);
    x.forEach((value, i) => close(value, game.x[i]));
  }
});

test('Each team pairing gives a valid forecast across the rest sliders', () => {
  for (const home of teams.values()) {
    for (const away of teams.values()) {
      if (home === away) continue;
      for (let hr = 0; hr <= 5; hr++) {
        for (let ar = 0; ar <= 5; ar++) {
          const x = CourtMath.features(home, away, hr, ar);
          const p = CourtMath.predict(x, data.coefficients);
          assert.ok(p > 0 && p < 1);
          const terms = CourtMath.contributions(x, data.coefficients);
          close(CourtMath.sigmoid(terms.reduce((sum, term) => sum + term.value, 0)), p);
        }
      }
    }
  }
});

test('The paper dashboard totals only include settled sample trades', () => {
  assert.equal(paper.synthetic, true);
  assert.deepEqual(paper.strategies.map(s => s.threshold), [5, 10, 15]);
  for (const strategy of paper.strategies) {
    const closed = strategy.trades.filter(t => t.net_pnl !== null);
    assert.equal(closed.length, strategy.wins + strategy.losses);
    assert.equal(strategy.trades.length - closed.length, strategy.open);
    for (const trade of strategy.trades) {
      assert.ok(teams.has(trade.team));
      assert.ok(trade.gap_pp >= strategy.threshold);
    }
    close(closed.reduce((sum, t) => sum + t.net_pnl, 0), strategy.net_pnl);
    close(closed.reduce((sum, t) => sum + t.fee, 0), strategy.fees);
    close(closed.reduce((sum, t) => sum + t.spread_cost, 0), strategy.spread_cost);
  }
});
