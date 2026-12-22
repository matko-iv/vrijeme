// Tests the rain hints under the hourly strip in docs/forecast.html.
// Run:  node test_rain_hints.js      (exit 0 = pass)

const fs = require('fs');
const path = require('path');

const html = fs.readFileSync(path.join(__dirname, 'docs', 'forecast.html'), 'utf8');
const start = html.indexOf('// ---- SKALA gating of near-term rain icons ----');
const end = html.indexOf('// Re-skin the current-weather icon', start);
if (start < 0 || end < 0) {
    console.error('FAIL: could not locate the rain region in docs/forecast.html');
    process.exit(1);
}
const { rainHints } = new Function(html.slice(start, end) + 'return { rainHints };')();

let failures = 0;
function check(what, pops, expected, opts = {}) {
    // pops start at 10:00 on 22 December; the clock says 10:30 unless opts.now is given
    const cells = pops.map((pop, i) => {
        const d = new Date(2026, 11, 22, 10 + i);
        const two = n => String(n).padStart(2, '0');
        return { datetime: `${d.getFullYear()}-${two(d.getMonth() + 1)}-${two(d.getDate())}T${two(d.getHours())}:00:00`,
                 pop, rain: opts.rain === undefined ? pop >= 0.36 : opts.rain };
    });
    const got = rainHints(cells, (opts.now || new Date(2026, 11, 22, 10, 30)).getTime());
    if (JSON.stringify(got) !== JSON.stringify(expected)) {
        failures++;
        console.error(`FAIL: ${what}\n  expected: ${JSON.stringify(expected)}\n  actual:   ${JSON.stringify(got)}`);
    } else console.log(`ok: ${what}`);
}

const dry = n => Array(n).fill(0.05);
const SHORT = ' moguća je kratka kiša, ali može i da ostane suvo.';
const LONG = ' kiša je vjerovatna, ali tačan sat nije siguran.';

check('a dry day has no hint', dry(48), []);
check('two hours alone', [...dry(4), 0.4, 0.42, ...dry(10)], ['Danas od 14 do 16 h' + SHORT]);
check('four hours in a row', [...dry(4), 0.32, 0.42, 0.5, 0.35, ...dry(10)], ['Danas od 14 do 18 h' + LONG]);
check('sure rain needs no hint', [...dry(4), 0.4, 0.7, 0.9, 0.8, 0.7, ...dry(5)], []);
check('one sure hour in a long unsure stretch', [...dry(4), 0.4, 0.45, 0.62, 0.45, 0.4, ...dry(5)],
      ['Danas od 14 do 19 h' + LONG]);
check('a short block with a sure hour', [...dry(4), 0.4, 0.7, ...dry(5)], []);
check('30-35% that the page shows as dry', [...dry(4), 0.31, 0.32, ...dry(5)], []);
check('both kinds, today and tomorrow', [...dry(2), 0.4, ...dry(15), 0.4, 0.4, 0.4, 0.4, ...dry(5), 0.5, ...dry(5)],
      ['Danas od 12 do 13 h i sjutra od 13 do 14 h' + SHORT, 'Sjutra od 4 do 8 h' + LONG]);
check('two on the same day', [...dry(2), 0.4, ...dry(3), 0.4, ...dry(5)], ['Danas od 12 do 13 h i od 16 do 17 h' + SHORT]);
check('across midnight', [...dry(12), 0.4, 0.4, 0.4, ...dry(5)], ['Danas od 22 do 1 h' + SHORT]);
check('until midnight', [...dry(12), 0.4, 0.4, ...dry(5)], ['Danas od 22 do 24 h' + SHORT]);
check('a block cut by the end of the forecast', [...dry(10), 0.4, 0.4], []);
check('hours that passed are left out', [0.4, 0.4, 0.4, 0.4, 0.4, ...dry(5)], ['Danas od 13 do 15 h' + SHORT],
      { now: new Date(2026, 11, 22, 13, 5) });
check('raining now, then unsure', [1, 0.5, 0.5, 0.4, 0.4, ...dry(5)], ['Danas od 11 do 15 h' + LONG]);
check('a forecast without chances', [null, undefined, null], [], { rain: true });

console.log(failures ? `\n${failures} test(s) FAILED` : '\nall tests passed');
process.exit(failures ? 1 : 0);
