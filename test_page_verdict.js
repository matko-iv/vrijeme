// Tests the unified page verdict (buildPageVerdict) in docs/forecast.html:
// verifies that past hours are excluded (never reverting to stale NWP icons)
// and that daily cards, warnings, hero card, hourly strip, rain hints, and
// charts all consume ONE reconciled verdict without contradicting each other.
// Run:  node test_page_verdict.js      (exit 0 = pass)

if (process.env.TZ !== 'Europe/Podgorica') {
    const r = require('child_process').spawnSync(process.execPath, [__filename], {
        stdio: 'inherit', env: Object.assign({}, process.env, { TZ: 'Europe/Podgorica' }),
    });
    process.exit(r.status === null ? 1 : r.status);
}

const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const html = fs.readFileSync(path.join(__dirname, 'docs', 'forecast.html'), 'utf8');
const source = html.match(/<script>([\s\S]*?)<\/script>/)[1];
const elements = new Map();
const context = vm.createContext({
    console, Date, Intl, Math, Number, String, Boolean, Array, Object, JSON,
    document: {
        getElementById(id) {
            if (!elements.has(id)) elements.set(id, { textContent: '', innerHTML: '', style: {} });
            return elements.get(id);
        },
        querySelectorAll: () => [],
    },
    setInterval() {},
});
vm.runInContext(source.replace(/^loadForecast\(\);$/m, ''), context);
vm.runInContext('drawChart = () => {};', context);

// Helper: build a synthetic 2-day forecast starting 2026-12-31T10:00 (CET = UTC+1)
function makeForecast(hourOverrides = {}) {
    const hourly = [];
    for (let i = 0; i < 36; i++) {
        const dt = new Date(Date.UTC(2026, 11, 31, 9 + i, 0, 0)); // 10:00 CET + i hours
        const pad = n => String(n).padStart(2, '0');
        const localStr = `${dt.getFullYear()}-${pad(dt.getMonth() + 1)}-${pad(dt.getDate())}T${pad(dt.getHours())}:00:00`;
        const h = {
            datetime: localStr,
            hour: dt.getHours(),
            temperature_2m: 12,
            temperature_2m_raw: 12,
            dew_point_2m: 9,
            wind_speed_10m: 3,
            wind_speed_10m_raw: 3,
            wind_gusts_10m: 5,
            wind_direction_10m: 180,
            relative_humidity_2m: 80,
            relative_humidity_2m_raw: 80,
            pressure_msl: 1015,
            pressure_msl_raw: 1015,
            cloud_cover: 85,
            cloud_cover_raw: 85,
            weather_code: i < 11 ? 63 : 3,           // stale v8 predicts heavy rain 10:00..20:00
            precipitation: i < 11 ? 2.5 : 0.0,       // 3h sum = 7.5 mm -> triggers Obilna kisa in raw v8
            precipitation_raw: i < 11 ? 2.0 : 0.0,
            precipitation_pop: i < 11 ? 0.78 : 0.1,
            ...(hourOverrides[i] || {}),
        };
        hourly.push(h);
    }
    return {
        generated: '2026-12-31T10:00:00',
        hourly_forecast: hourly,
        daily_summary: [
            {
                date: '2026-12-31', day_name: 'Thursday',
                temp_min: 10, temp_max: 14, wind_max: 5, wind_dir_avg: 180,
                precip_total: 27.5, rain_hours: 11, precip_probability: 100,
                humidity_avg: 80, pressure_avg: 1015,
                weather_icon: 'heavy_rain', weather_desc: 'Jaka kiša',
                day_narrative: 'Od 10 do 21 h pada jaka kiša (oko 27 mm).',
            },
            {
                date: '2027-01-01', day_name: 'Friday',
                temp_min: 8, temp_max: 13, wind_max: 4, wind_dir_avg: 90,
                precip_total: 0, rain_hours: 0, precip_probability: 10,
                humidity_avg: 65, pressure_avg: 1020,
                weather_icon: 'partly_cloudy', weather_desc: 'Djelimično oblačno',
                day_narrative: 'Sjutra suvo i djelimično oblačno.',
            },
        ],
    };
}

// Live scenario at 12:20 CET (11:20Z):
// - 10:00 and 11:00 are PAST hours (must disappear, NEVER show stale rain!)
// - 12:00 (current) is DRY by SKALA NOWCAST (DGMR) and IBUDVA5 gauge (0 mm)
// - 13:00..17:00 are DRY by coast_net_2026 (15-28% wet)
// - 18:00..20:00 remain v8 rain (2.5 mm/h, 78%)
const NOW_1220 = Date.parse('2026-12-31T11:20:00Z');
const data = makeForecast();
const liveDryAfternoon = {
    nowcast: {
        ok: true, base_epoch_ms: Date.parse('2026-12-31T11:10:00Z'),
        now: { point_mmh: 0, disc_max_mmh: 0 }, series: [],
        hourly_mm: [
            { hour: '2026-12-31T11:00:00Z', mm: 0, covered_min: 50, peak_point_mmh: 0, peak_disc_mmh: 0 },
            { hour: '2026-12-31T12:00:00Z', mm: 0, covered_min: 30, peak_point_mmh: 0, peak_disc_mmh: 0 },
        ],
    },
    radar: null,
    coastNet: {
        generated_utc: '2026-12-31T11:12:00Z',
        radar_ok: true,
        towns: [{
            name: 'Budva',
            hourly_6h: [
                { lead_h: 1, start_utc: '2026-12-31T11:15:00Z', end_utc: '2026-12-31T12:15:00Z', wet_pct: 14, heavy_pct: 1 },
                { lead_h: 2, start_utc: '2026-12-31T12:15:00Z', end_utc: '2026-12-31T13:15:00Z', wet_pct: 22, heavy_pct: 2 },
                { lead_h: 3, start_utc: '2026-12-31T13:15:00Z', end_utc: '2026-12-31T14:15:00Z', wet_pct: 25, heavy_pct: 3 },
                { lead_h: 4, start_utc: '2026-12-31T14:15:00Z', end_utc: '2026-12-31T15:15:00Z', wet_pct: 28, heavy_pct: 3 },
                { lead_h: 5, start_utc: '2026-12-31T15:15:00Z', end_utc: '2026-12-31T16:15:00Z', wet_pct: 26, heavy_pct: 2 },
                { lead_h: 6, start_utc: '2026-12-31T16:15:00Z', end_utc: '2026-12-31T17:15:00Z', wet_pct: 20, heavy_pct: 1 },
            ],
        }],
    },
    station: {
        epoch: Math.floor(NOW_1220 / 1000) - 300,
        local_time: '2026-12-31T12:15:00',
        temperature_2m: 15.0, relative_humidity_2m: 72, wind_speed_10m: 2.0, pressure_msl: 1016,
        rain_mm: { last_10min: 0, last_20min: 0, last_60min: 0, last_180min: 0, this_hour: 0 },
    },
};

const origCopy = structuredClone(data);
const v = context.buildPageVerdict(data, liveDryAfternoon, NOW_1220);
assert.deepEqual(data, origCopy, 'buildPageVerdict must not mutate input data');

// 1. Past hours (10:00 and 11:00) are completely excluded
assert.equal(v.hours[0].datetime, '2026-12-31T12:00:00', 'first hour is current hour 12:00 (past 10h/11h removed)');
assert.equal(v.hours.some(h => h.hour === 10 && h.date === '2026-12-31'), false, 'past 10:00 excluded');
assert.equal(v.hours.some(h => h.hour === 11 && h.date === '2026-12-31'), false, 'past 11:00 excluded');
assert.equal(v.current.datetime, '2026-12-31T12:00:00', 'hero current matches first active hour');

// 2. Current hour + afternoon (12:00..17:00) are ALL consistently dry across icons, mm, warnings
for (const hr of [12, 13, 14, 15, 16, 17]) {
    const h = v.hours.find(x => x.date === '2026-12-31' && x.hour === hr);
    assert.ok(h, `hour ${hr} present`);
    assert.equal(h.isRain, false, `${hr}:00 stripped dry`);
    assert.equal(h.weather_code, 3, `${hr}:00 shows overcast cloud (3) instead of rain`);
    assert.equal(h.precipitation, 0, `${hr}:00 precipitation is 0 mm (matches chart & strip)`);
    assert.equal(h.rainText, '', `${hr}:00 rainText empty`);
}
assert.equal(v.current.isRain, false, 'hero card agrees: dry now');
assert.ok(v.current.temperature_2m > 14.5 && v.current.temperature_2m <= 15.0, 'hero card has IBUDVA5 corrected temperature');
assert.equal(v.warnings.some(w => w.kind === 'rainHeavy'), false, 'stale Obilna kisa warning removed');
assert.equal(v.warnings.some(w => w.kind === 'shower'), false, 'no false shower warning');

// 3. Remaining evening hours (18:00..20:00) beyond coast_net stay v8 rain (3h x 2.5 mm = 7.5 mm)
const todayCard = v.days[0];
assert.equal(todayCard.liveUpdated, true, 'Today card reconciled with live verdict');
assert.equal(todayCard.rain_hours, 3, 'Today card rain_hours matches remaining hourly strip (3h, not stale 11h)');
assert.equal(todayCard.precip_total, 7.5, 'Today card precip_total matches hourly strip & chart (7.5 mm, not 27.5 mm)');
assert.notEqual(todayCard.condition.icon, 'heavy_rain', 'Today card downgraded from stale heavy_rain');
assert.ok(todayCard.narrative.includes('od 18 do 21 h'), 'Today narrative matches exact remaining rain span: ' + todayCard.narrative);
assert.ok(!todayCard.narrative.includes('Od 10 do 21 h'), 'Stale morning rain narrative replaced');

// 4. Tomorrow card untouched (no live feeds reach 2027-01-01)
const tomCard = v.days[1];
assert.equal(tomCard.liveUpdated, false, 'Tomorrow card keeps published summary');
assert.equal(tomCard.narrative, 'Sjutra suvo i djelimično oblačno.', 'Tomorrow narrative preserved');

// 5. All-dry afternoon + evening: if evening is also dry, Today card flips completely to dry
const allDryData = makeForecast({ 8: { weather_code: 3, precipitation: 0, precipitation_pop: 0.1 },
                                  9: { weather_code: 3, precipitation: 0, precipitation_pop: 0.1 },
                                  10: { weather_code: 3, precipitation: 0, precipitation_pop: 0.1 } });
const vDry = context.buildPageVerdict(allDryData, liveDryAfternoon, NOW_1220);
assert.equal(vDry.days[0].rain_hours, 0, 'all-dry Today has 0 rain hours');
assert.equal(vDry.days[0].precip_total, 0, 'all-dry Today has 0 mm');
assert.equal(vDry.days[0].condition.icon, 'cloudy', 'all-dry Today icon is cloudy (not rain)');
assert.ok(vDry.days[0].narrative.includes('suvo'), 'all-dry Today narrative says dry: ' + vDry.days[0].narrative);

// 6. Live UPGRADE: dry v8 upgraded to rain by coast_net_2026 -> hourly strip, chart, and Today card all agree
const dryV8 = makeForecast();
dryV8.hourly_forecast.forEach(h => { h.weather_code = 2; h.precipitation = 0; h.precipitation_pop = 0.08; h.cloud_cover = 60; });
dryV8.daily_summary[0].weather_icon = 'partly_cloudy';
dryV8.daily_summary[0].weather_desc = 'Djelimično oblačno';
dryV8.daily_summary[0].precip_total = 0;
dryV8.daily_summary[0].rain_hours = 0;
dryV8.daily_summary[0].day_narrative = 'Danas suvo.';
const liveWetUpgrade = {
    ...liveDryAfternoon,
    coastNet: {
        generated_utc: '2026-12-31T11:12:00Z',
        radar_ok: true,
        towns: [{
            name: 'Budva',
            hourly_6h: [
                { lead_h: 1, start_utc: '2026-12-31T11:15:00Z', end_utc: '2026-12-31T12:15:00Z', wet_pct: 10, heavy_pct: 0 },
                { lead_h: 2, start_utc: '2026-12-31T12:15:00Z', end_utc: '2026-12-31T13:15:00Z', wet_pct: 75, heavy_pct: 55 },
                { lead_h: 3, start_utc: '2026-12-31T13:15:00Z', end_utc: '2026-12-31T14:15:00Z', wet_pct: 80, heavy_pct: 60 },
                { lead_h: 4, start_utc: '2026-12-31T14:15:00Z', end_utc: '2026-12-31T15:15:00Z', wet_pct: 20, heavy_pct: 0 },
                { lead_h: 5, start_utc: '2026-12-31T15:15:00Z', end_utc: '2026-12-31T16:15:00Z', wet_pct: 10, heavy_pct: 0 },
                { lead_h: 6, start_utc: '2026-12-31T16:15:00Z', end_utc: '2026-12-31T17:15:00Z', wet_pct: 5, heavy_pct: 0 },
            ],
        }],
    },
};
const vWet = context.buildPageVerdict(dryV8, liveWetUpgrade, NOW_1220);
const h14 = vWet.hours.find(h => h.date === '2026-12-31' && h.hour === 14);
assert.equal(h14.isRain, true, '14:00 upgraded to rain by coast_net_2026');
assert.equal(h14.weather_code, 63, '14:00 upgraded to moderate rain (63) on >=50% heavy');
assert.equal(h14.possible, false, '14:00 >=60% is solid rain icon, not dimmed');
assert.equal(h14.popText, '79%', '14:00 shows calibrated PoP without "moguća"');
assert.equal(vWet.days[0].condition.icon, 'rain', 'Today card upgrades to rain to match strip');
assert.ok(vWet.days[0].narrative.includes('kiša'), 'Today narrative mentions rain: ' + vWet.days[0].narrative);

// 7. Hour rollover (12:20 -> 13:05): 12:00 vanishes cleanly, 13:00 becomes current
const vNext = context.buildPageVerdict(data, liveDryAfternoon, Date.parse('2026-12-31T12:05:00Z'));
assert.equal(vNext.hours[0].datetime, '2026-12-31T13:00:00', 'after 13:00 rollover, 12:00 is dropped');
assert.equal(vNext.current.datetime, '2026-12-31T13:00:00', 'hero card advances to 13:00');

// 8. Hero card vs SKALA NOWCAST status line must NEVER contradict each other:
// 8a. Exact 17:19 CET live bug: SKALA says RAIN_NOW with pt=0.12 at lead 10 + IBUDVA5 has
//     0.26 mm in 10 min / 0.77 mm in 20 min / 0.51 mm this hour -> hero MUST say rain (not Oblačno)
//     and keep the measured 0.5 mm!
const NOW_1719 = Date.parse('2026-12-31T16:19:00Z');
const live1719 = {
    nowcast: {
        ok: true, base_epoch_ms: Date.parse('2026-12-31T16:05:00Z'),
        now: { point_mmh: 0.86, disc_max_mmh: 7.49, raining: true },
        verdict: { state: 'RAIN_NOW', line_sr: 'kiša nad Budvom — slaba kiša, do ~0.9 mm/h u narednih 80 min' },
        series: [
            { lead_min: 5, point_mmh: 0.40, disc_max_mmh: 3.11 },
            { lead_min: 10, point_mmh: 0.12, disc_max_mmh: 1.16 },
            { lead_min: 20, point_mmh: 0.0, disc_max_mmh: 0.61 },
            { lead_min: 45, point_mmh: 0.35, disc_max_mmh: 3.0 },
        ],
        hourly_mm: [
            { hour: '2026-12-31T16:00:00Z', mm: 0.18, covered_min: 55, peak_point_mmh: 0.89, peak_disc_mmh: 4.83 },
        ],
    },
    radar: null, coastNet: null,
    station: {
        epoch: Math.floor(NOW_1719 / 1000) - 240,
        local_time: '2026-12-31T17:15:00',
        temperature_2m: 13.6, relative_humidity_2m: 95, wind_speed_10m: 1.8, pressure_msl: 1015,
        rain_mm: { last_10min: 0.26, last_20min: 0.77, last_60min: 1.78, last_180min: 3.05, this_hour: 0.51 },
    },
};
const v1719 = context.buildPageVerdict(data, live1719, NOW_1719);
assert.equal(v1719.current.isRain, true, '17:19 CET: hero shows rain (not Oblačno) while RAIN_NOW + gauge 0.51 mm');
assert.equal(v1719.current.precipitation, 0.51, '17:19 CET: hero & strip preserve measured 0.51 mm');
assert.ok(v1719.statusLine && v1719.statusLine.html.includes('kiša nad Budvom'), '17:19 CET: status line agrees with hero');

// 8b. Same RAIN_NOW JSON 10 min later (age 24 min) when series pt=0 and gauge is dry ->
//     hero is Oblačno AND statusLine must NOT parrot stale "kiša nad Budvom"!
const NOW_1729 = Date.parse('2026-12-31T16:29:00Z');
const live1729Dry = {
    ...live1719,
    station: {
        ...live1719.station,
        epoch: Math.floor(NOW_1729 / 1000) - 120,
        local_time: '2026-12-31T17:27:00',
        rain_mm: { last_10min: 0, last_20min: 0, last_60min: 0, last_180min: 0, this_hour: 0 },
    },
};
const v1729 = context.buildPageVerdict(data, live1729Dry, NOW_1729);
assert.equal(v1729.current.isRain, false, '17:29 CET: dry when pt=0 and gauge=0');
assert.ok(v1729.statusLine && v1729.statusLine.html.includes('trenutno bez kiše'),
          '17:29 CET: statusLine flips to trenutno bez kiše instead of stale RAIN_NOW: ' + (v1729.statusLine && v1729.statusLine.html));
assert.ok(v1729.statusLine.html.includes('nova kiša za ~'), '17:29 CET: notes upcoming wave at lead 45');

// 8c. Gauge raining right now while DGMR says NO_RAIN -> statusLine agrees with hero (raining!)
const liveGaugeOnly = {
    ...live1719,
    nowcast: {
        ok: true, base_epoch_ms: Date.parse('2026-12-31T16:05:00Z'),
        now: { point_mmh: 0, disc_max_mmh: 0, raining: false },
        verdict: { state: 'NO_RAIN', line_sr: 'nema kiše nad Budvom' },
        series: [{ lead_min: 10, point_mmh: 0, disc_max_mmh: 0 }],
        hourly_mm: [{ hour: '2026-12-31T16:00:00Z', mm: 0, covered_min: 55, peak_point_mmh: 0, peak_disc_mmh: 0 }],
    },
};
const vGauge = context.buildPageVerdict(data, liveGaugeOnly, NOW_1719);
assert.equal(vGauge.current.isRain, true, 'gauge raining overrides NO_RAIN on hero');
assert.ok(vGauge.statusLine && vGauge.statusLine.html.includes('pada kiša'),
          'statusLine agrees with gauge instead of saying nema kiše: ' + (vGauge.statusLine && vGauge.statusLine.html));

console.log('Unified page verdict: all tests passed.');
