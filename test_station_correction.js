// Tests the station correction in docs/forecast.html and the /station route of
// cloudflare/dhmz_radar_proxy.js.
// Run:  node test_station_correction.js      (exit 0 = pass)
//
// The page code is sliced from the real source between the two markers below.

const fs = require('fs');
const path = require('path');

const MARK_START = '// ---- Station correction of the next hours ----';
const MARK_END = '// Writes the corrected numbers';

const html = fs.readFileSync(path.join(__dirname, 'docs', 'forecast.html'), 'utf8');
const start = html.indexOf(MARK_START);
const end = html.indexOf(MARK_END, start);
if (start < 0 || end < 0) {
    console.error('FAIL: could not locate the station region in docs/forecast.html');
    process.exit(1);
}
const gate = html.slice(html.indexOf('// ---- SKALA gating of near-term rain icons ----'),
                       html.indexOf('// Re-skin the current-weather icon'));
const { stationCorrections, stationRain, stationRainingNow, gaugeCell } = new Function(
    "const DHMZ_PROXY_URL = '';" + gate + html.slice(start, end)
    + 'return { stationCorrections, stationRain, stationRainingNow, gaugeCell };')();

let failures = 0;
function near(actual, expected, what) {
    const ok = actual === expected || Math.abs(actual - expected) < 1e-3;
    if (!ok) { failures++; console.error(`FAIL: ${what}\n  expected: ${expected}\n  actual:   ${actual}`); }
    else console.log(`ok: ${what}`);
}

const NOW = Date.parse('2026-12-22T09:30:00Z');         // 10:30 in Budva
const hours = [];
for (let i = 9; i < 23; i++) {
    hours.push({ datetime: `2026-12-22T${String(i).padStart(2, '0')}:00:00`,
                 temperature_2m: 10, wind_speed_10m: 1, relative_humidity_2m: 90, pressure_msl: 1010 });
}
const reading = extra => Object.assign({ epoch: NOW / 1000, local_time: '2026-12-22T10:30:00' }, extra);
const at = h => `2026-12-22T${h}:00:00`;

let c = stationCorrections(hours, reading({ temperature_2m: 12 }), NOW);
near(c[at('10')].temperature_2m, 12, 'the current hour takes the full temperature error');
near(c[at('11')].temperature_2m, 10 + 2 * Math.exp(-1 / 2.5), 'one hour ahead keeps exp(-1/2.5) of it');
near(c[at('18')], undefined, 'nothing is changed 8 h ahead');
near(c[at('09')], undefined, 'past hours are left alone');
near(c[at('10')].wind_speed_10m, undefined, 'a variable the station does not report is left alone');

hours[2].temperature_2m = 14;                           // 11:00 cell
c = stationCorrections(hours, reading({ local_time: '2026-12-22T11:00:00', temperature_2m: 13 }), NOW);
near(c[at('11')].temperature_2m, 14 + Math.exp(-0.5 / 2.5), 'the forecast is interpolated between hours');
hours[2].temperature_2m = 10;

near(Object.keys(stationCorrections(hours, reading({ temperature_2m: 12 }), NOW + 21 * 60000)).length, 0,
     'a reading older than 20 min is ignored');
near(Object.keys(stationCorrections(hours, reading({ temperature_2m: 25 }), NOW)).length, 0,
     'an implausible difference is ignored');
near(Object.keys(stationCorrections(hours, null, NOW)).length, 0, 'no reading, no correction');
near(Object.keys(stationCorrections(hours.slice(5), reading({ temperature_2m: 12 }), NOW)).length, 0,
     'a forecast that starts later is left alone');
c = stationCorrections(hours, reading({ wind_speed_10m: 0, relative_humidity_2m: 110 }), NOW);
near(c[at('10')].wind_speed_10m, 0.55, 'wind keeps 45% of the error');
near(c[at('10')].relative_humidity_2m, 100, 'humidity stops at 100%');

// Rain: reference values computed from the fitted coefficients in Python.
const dry = { last_10min: 0, last_20min: 0, last_60min: 0, last_180min: 0, this_hour: 0 };
const wet = { last_10min: 0.5, last_20min: 0.5, last_60min: 1, last_180min: 1, this_hour: 1 };
const rainy = hours.map(h => ({ ...h, precipitation_pop: h.datetime === at('10') ? 0.4 : 0.3 }));
let g = stationRain(rainy, reading({ rain_mm: dry }), NOW);
near(g[at('10')].pop, 0.11397, 'a dry gauge lowers the chance for the rest of this hour');
near(g[at('11')].pop, 0.24288, 'and a little for the next hour');
near(g[at('12')], undefined, 'the gauge says nothing about later hours');
g = stationRain(rainy, reading({ rain_mm: wet }), NOW);
near(g[at('10')].pop, 0.69819, 'a wet gauge raises this hour');
near(g[at('11')].pop, 0.6168, 'and the next one');
near(g[at('10')].measured, 1, 'the measured rain is passed on');
near(Object.keys(stationRain(rainy, reading({ rain_mm: null }), NOW)).length, 0, 'no gauge, no rain correction');
near(Object.keys(stationRain(rainy, reading({ rain_mm: wet }), NOW + 21 * 60000)).length, 0, 'an old gauge reading is ignored');
near(stationRainingNow(reading({ rain_mm: wet }), NOW), true, 'two tips in 10 min mean rain now');
near(stationRainingNow(reading({ rain_mm: { ...wet, last_10min: 0.25 } }), NOW), false, 'one tip does not');

const rainCell = { code: 63, mm: 1.4, pop: 0.5 }, clearCell = { code: 2, mm: 0, pop: 0.1 };
near(gaugeCell(rainCell, 60, undefined), rainCell, 'a cell without a gauge correction is untouched');
let k = gaugeCell(rainCell, 60, { pop: 0.2, measured: 0 });
near(k.code, 2, 'rain the gauge rules out loses its icon');
near(k.mm, 0, 'and its amount');
k = gaugeCell(clearCell, 60, { pop: 0.6, measured: 0 });
near(k.code, 61, 'rain only the gauge expects gets a light rain icon');
near(k.pop, 0.6, 'and its chance');
k = gaugeCell({ ...clearCell, mm: 0.3 }, 60, { pop: 0.1, measured: 0.8 });
near(k.mm, 0.8, 'rain already measured this hour stays on the card');
near(gaugeCell({ code: 95, mm: 5, pop: 0.5 }, 90, { pop: 0.1, measured: 0 }).code, 95, 'a thunderstorm stays');

(async () => {
    const src = fs.readFileSync(path.join(__dirname, 'cloudflare', 'dhmz_radar_proxy.js'), 'utf8');
    const worker = await import('data:text/javascript,' + encodeURIComponent(src));
    const row = (min, tempAvg, windspeedAvg) => ({
        epoch: NOW / 1000 + min * 60, obsTimeLocal: `2026-12-22 10:${30 + min}:00`, humidityAvg: 80,
        metric: { tempAvg, windspeedAvg, pressureMax: 1009 },
    });
    const obs = [row(-20, 30, 99), row(-10, 10, 3.6), row(-5, null, 3.6), row(0, 12, 7.2)];
    const s = worker.summarizeStation(obs);
    near(s.temperature_2m, 11, 'worker averages the last 15 min and skips missing values');
    near(s.wind_speed_10m, 1.33, 'worker converts km/h to m/s');
    near(s.local_time, '2026-12-22T10:30:00', 'worker returns the station local time');
    near(worker.summarizeStation([row(0, null, null)]).temperature_2m, null, 'a dead sensor stays null');
    near(worker.summarizeStation([]), null, 'no records, no reading');

    // Rain gauge: 12 records, 0.25 mm at -15 min and 0.5 mm at -5 min
    const gauge = (min, total, stamp) => ({ epoch: NOW / 1000 + min * 60, humidityAvg: 80,
        obsTimeLocal: stamp || new Date(NOW + 3600000 + min * 60000).toISOString().slice(0, 19).replace('T', ' '),
        metric: { precipTotal: total } });
    const series = [];
    for (let min = -60; min <= 0; min += 5) series.push(gauge(min, 3 + (min >= -15 ? 0.25 : 0) + (min >= -5 ? 0.5 : 0)));
    let rain = worker.summarizeStation(series).rain_mm;
    near(rain.last_10min, 0.5, 'worker: rain of the last 10 min');
    near(rain.last_20min, 0.75, 'worker: rain of the last 20 min');
    near(rain.this_hour, 0.75, 'worker: rain since the hour began');
    near(worker.summarizeStation(series.slice(-5)).rain_mm, null, 'worker: too few records give no rain reading');
    const midnight = series.map((o, i) => gauge(-60 + i * 5, i < 7 ? 20 : 0.25 * (i - 6),
        i < 7 ? `2026-12-21 23:${30 + i * 5 > 59 ? 59 : 30 + i * 5}:00` : `2026-12-22 00:${String((i - 7) * 5).padStart(2, '0')}:00`));
    rain = worker.summarizeStation(midnight).rain_mm;
    near(rain.last_60min, 1.5, 'worker: the counter restart at midnight is not lost rain');

    const realFetch = global.fetch;
    const get = p => worker.default.fetch(new Request('https://x.test' + p), {});
    global.fetch = async () => new Response(JSON.stringify({ observations: obs }));
    let r = await get('/station');
    near(r.status, 200, '/station answers');
    near(r.headers.get('Access-Control-Allow-Origin'), '*', '/station sends CORS');
    near((await r.json()).temperature_2m, 11, '/station returns the summary');
    global.fetch = async () => { throw new Error('down'); };
    r = await get('/station');
    near(r.status, 502, '/station answers 502 when the station feed is down');
    global.fetch = async url => { near(String(url).includes('vrijeme.hr'), true, 'other paths still serve the radar');
                                  return new Response('png'); };
    near((await get('/')).status, 200, 'the radar route answers');

    // Scheduled workflow dispatch cadence (budva-radar + coast_rain)
    const utcAt = hm => Date.parse(`2026-12-29T${hm}:00Z`);
    near(worker.shouldRunCoastRain(utcAt('12:00'), false), true, 'dry coast_rain runs at :00');
    near(worker.shouldRunCoastRain(utcAt('12:10'), false), false, 'dry coast_rain skips :10');
    near(worker.shouldRunCoastRain(utcAt('12:20'), false), false, 'dry coast_rain skips :20');
    near(worker.shouldRunCoastRain(utcAt('12:30'), false), true, 'dry coast_rain runs at :30');
    near(worker.shouldRunCoastRain(utcAt('12:40'), false), false, 'dry coast_rain skips :40');
    near(worker.shouldRunCoastRain(utcAt('12:50'), false), false, 'dry coast_rain skips :50');
    near(worker.shouldRunCoastRain(utcAt('12:29'), false), true, 'dry coast_rain tolerates -1 min jitter');
    near(worker.shouldRunCoastRain(utcAt('12:10'), true), true, 'wet coast_rain runs every 10 min');

    const mockCron = async (hm, rainMm, env, failUrlPart) => {
        const calls = [];
        global.fetch = async (url, opts) => {
            const u = String(url);
            if (u.includes('open-meteo.com')) {
                return new Response(JSON.stringify([{ hourly: { time: ['t0'], precipitation_gfs: [rainMm] } }]));
            }
            calls.push({ url: u, auth: opts.headers.Authorization });
            if (failUrlPart && u.includes(failUrlPart)) return new Response('forbidden', { status: 403 });
            return new Response(null, { status: 204 });
        };
        let err = null;
        try { await worker.default.scheduled({ scheduledTime: utcAt(hm) }, env); } catch (e) { err = e; }
        return { calls, err };
    };

    let res = await mockCron('12:00', 0, { GITHUB_TOKEN: 'tok1' });
    near(res.err, null, 'dry :00 succeeds');
    near(res.calls.length, 1, 'dry :00 dispatches 1 workflow');
    near(res.calls[0].url.includes('coast_rain.yml/dispatches'), true, 'dry :00 dispatches coast_rain only');

    res = await mockCron('12:10', 0, { GITHUB_TOKEN: 'tok1' });
    near(res.err, null, 'dry :10 succeeds');
    near(res.calls.length, 0, 'dry :10 dispatches nothing');

    res = await mockCron('12:10', 0.8, { GITHUB_TOKEN: 'tok1', VRIJEME_GITHUB_TOKEN: 'tok2' });
    near(res.err, null, 'wet :10 succeeds');
    near(res.calls.length, 2, 'wet :10 dispatches both nowcast and coast_rain');
    near(res.calls.find(c => c.url.includes('nowcast.yml')).auth, 'Bearer tok1', 'nowcast uses GITHUB_TOKEN');
    near(res.calls.find(c => c.url.includes('coast_rain.yml')).auth, 'Bearer tok2', 'coast_rain prefers VRIJEME_GITHUB_TOKEN');

    res = await mockCron('12:10', 0.8, { GITHUB_TOKEN: 'tok1' }, 'coast_rain.yml');
    near(res.calls.length, 2, 'a coast_rain failure does not block budva-radar nowcast');
    near(res.err !== null && res.err.message.includes('HTTP 403'), true, 'and still surfaces the error to cron logs');

    global.fetch = realFetch;

    if (failures) { console.error(`${failures} FAILED`); process.exit(1); }
    console.log('all tests passed');
})();
