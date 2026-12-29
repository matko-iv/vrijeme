// Cloudflare Worker: serves DHMZ's Uljenje radar image with CORS headers, so
// docs/forecast.html can read its pixels in the browser. vrijeme.hr itself does
// not send Access-Control-Allow-Origin.
//
// /station returns the latest IBUDVA5 reading as JSON: the mean of the 5-min
// records from its last 15 minutes, and what its rain gauge caught in the last 10,
// 20, 60 and 180 minutes. forecast.html corrects the next hours with it.
//
// Every 10 min the cron dispatches GitHub Actions via workflow_dispatch (bypassing
// GitHub's heavily throttled native schedule queue):
//   - budva-radar (nowcast.yml): every 10 min when a weather model expects rain near Budva.
//   - vrijeme (coast_rain.yml): every 10 min when rain is near, and every 30 min (:00, :30)
//     when dry so primorje.html stays fresh without burning runs on clear skies.
// Needs GITHUB_TOKEN (fine-grained PAT with "Actions: read and write" on budva-radar and
// vrijeme), or an optional separate VRIJEME_GITHUB_TOKEN for matko-iv/vrijeme.
//
// Deploy: npx wrangler deploy cloudflare/dhmz_radar_proxy.js --name dhmz-radar
//             --compatibility-date 2026-10-01 --triggers "*/10 * * * *"
// DHMZ_PROXY_URL in docs/forecast.html holds its URL. Nothing to run afterwards;
// the free plan covers 100k requests a day.

const SOURCE = 'https://vrijeme.hr/uljenje-stat.png';

const STATION_API = 'https://api.weather.com/v2/pws/';
// Key of the wunderground.com front end, the same one wu_scraper.py uses. If it
// stops working, set a WU_API_KEY secret on the Worker.
const WU_WEB_KEY = '6532d6454b8aa370768e63d6ba5a832e';
const STATION_WINDOW_S = 15 * 60;

const NOWCAST_WORKFLOW = 'https://api.github.com/repos/matko-iv/budva-radar/actions/workflows/nowcast.yml';
const COAST_RAIN_WORKFLOW = 'https://api.github.com/repos/matko-iv/vrijeme/actions/workflows/coast_rain.yml';
const BUDVA = { lat: 42.2864, lon: 18.84 };
// Rain is near when any model has this much in one hour, from the past hour to three
// hours ahead, at Budva or 35 km around it. On the 2026 summer radar log that was on
// 31% of the time and missed none of the rain.
const RAIN_MODELS = 'icon_seamless,ecmwf_ifs025,gfs_seamless,italia_meteo_arpae_icon_2i,meteofrance_seamless';
const RAIN_NEAR_KM = 35;
const RAIN_NEAR_MM = 0.3;

export default {
    async fetch(request, env) {
        if (request.method === 'OPTIONS') {
            return new Response(null, { headers: corsHeaders() });
        }
        if (new URL(request.url).pathname === '/station') return stationResponse(env);
        // Cache at the edge for a minute: DHMZ updates every 5-10 min, and every
        // visitor of the page then shares one upstream request.
        const upstream = await fetch(SOURCE, {
            headers: { 'User-Agent': 'budva-forecast/1.0 (radar status for one location)' },
            cf: { cacheTtl: 60, cacheEverything: true },
        });
        const headers = new Headers(corsHeaders());
        for (const name of ['Content-Type', 'Last-Modified', 'ETag']) {
            const value = upstream.headers.get(name);
            if (value) headers.set(name, value);
        }
        headers.set('Cache-Control', 'public, max-age=60');
        // The page revalidates every 2 min: an unchanged frame costs a 304, not the PNG.
        const etag = upstream.headers.get('ETag');
        if (upstream.ok && etag && request.headers.get('If-None-Match') === etag) {
            return new Response(null, { status: 304, headers });
        }
        return new Response(upstream.body, { status: upstream.status, headers });
    },

    async scheduled(event, env) {
        const wet = await rainNear();
        const tasks = [];
        if (wet) {
            tasks.push(dispatchWorkflow(NOWCAST_WORKFLOW, env.GITHUB_TOKEN, 'budva-radar nowcast'));
        }
        if (shouldRunCoastRain(event && event.scheduledTime != null ? event.scheduledTime : Date.now(), wet)) {
            tasks.push(dispatchWorkflow(
                COAST_RAIN_WORKFLOW,
                env.VRIJEME_GITHUB_TOKEN || env.GITHUB_TOKEN,
                'vrijeme coast_rain',
            ));
        }
        if (!tasks.length) return;
        const results = await Promise.allSettled(tasks);
        const failed = results.filter(r => r.status === 'rejected').map(r => r.reason);
        if (failed.length) {
            throw new Error(failed.map(e => (e && e.message) || String(e)).join('; '));
        }
    },
};

// Every 10 min when rain is near (matches coast_net_2026's 10-min radar lags),
// and every 30 min (:00, :30 UTC, +-4 min jitter tolerant) when dry.
export function shouldRunCoastRain(scheduledTimeMs, isRainNear) {
    if (isRainNear) return true;
    const min = new Date(scheduledTimeMs).getUTCMinutes();
    return (Math.round(min / 10) * 10) % 30 === 0;
}

async function dispatchWorkflow(workflowUrl, token, label) {
    if (!token) throw new Error(`Missing GitHub token for ${label}`);
    const r = await fetch(`${workflowUrl}/dispatches`, {
        method: 'POST',
        headers: {
            'Accept': 'application/vnd.github+json',
            'Authorization': `Bearer ${token}`,
            'User-Agent': 'dhmz-radar-worker',
        },
        body: JSON.stringify({ ref: 'main' }),
    });
    // Thrown, so the failed run shows up in the Worker's cron log.
    if (!r.ok) {
        const body = (await r.text().catch(() => '')).slice(0, 200);
        throw new Error(`GitHub refused ${label}: HTTP ${r.status}${body ? ' ' + body : ''}`);
    }
}

// True when the models cannot be read: a needless nowcast is better than a missed one.
async function rainNear() {
    const points = [BUDVA];
    for (let deg = 0; deg < 360; deg += 45) {
        const a = deg * Math.PI / 180;
        points.push({
            lat: BUDVA.lat + RAIN_NEAR_KM * Math.cos(a) / 110.57,
            lon: BUDVA.lon + RAIN_NEAR_KM * Math.sin(a) / (111.32 * Math.cos(BUDVA.lat * Math.PI / 180)),
        });
    }
    try {
        const query = new URLSearchParams({
            latitude: points.map(p => p.lat.toFixed(3)).join(),
            longitude: points.map(p => p.lon.toFixed(3)).join(),
            hourly: 'precipitation', models: RAIN_MODELS, forecast_hours: '4', timezone: 'UTC',
        });
        const r = await fetch(`https://api.open-meteo.com/v1/forecast?${query}`, {
            signal: AbortSignal.timeout(10000),
        });
        if (!r.ok) throw new Error(`HTTP ${r.status}`);
        const amounts = (await r.json()).flatMap(point => Object.entries(point.hourly)
            .filter(([name]) => name !== 'time').flatMap(([, values]) => values))
            .filter(Number.isFinite);
        if (!amounts.length) throw new Error('no values');
        return Math.max(...amounts) >= RAIN_NEAR_MM;
    } catch (e) {
        console.log(`Open-Meteo: ${e.message}, starting the nowcast anyway`);
        return true;
    }
}

async function stationResponse(env) {
    let reading = null;
    try {
        // Today's records start at midnight, so the first hours need yesterday's too.
        const days = [stationRecords('observations/all/1day', {}, env)];
        const now = Date.now();
        if (Number(budvaTime(now).slice(11, 13)) < 3) {
            const yesterday = budvaTime(now - 12 * 3600000).slice(0, 10).replaceAll('-', '');
            days.push(stationRecords('history/all', { date: yesterday }, env));
        }
        reading = summarizeStation((await Promise.all(days)).flat());
    } catch (e) { /* answered as unavailable below */ }
    return new Response(JSON.stringify(reading || { error: 'station unavailable' }), {
        status: reading ? 200 : 502,
        headers: {
            ...corsHeaders(),
            'Content-Type': 'application/json',
            'Cache-Control': reading ? 'public, max-age=60' : 'no-store',
        },
    });
}

async function stationRecords(endpoint, extra, env) {
    try {
        const query = new URLSearchParams({
            stationId: 'IBUDVA5', format: 'json', units: 'm', numericPrecision: 'decimal',
            apiKey: (env && env.WU_API_KEY) || WU_WEB_KEY, ...extra,
        });
        // The station reports every 5 min; all visitors share one request per 2 min.
        const upstream = await fetch(`${STATION_API}${endpoint}?${query}`, {
            headers: { 'Accept': 'application/json' },
            signal: AbortSignal.timeout(8000),
            cf: { cacheEverything: true, cacheTtlByStatus: { '200-299': 120, '300-599': 0 } },
        });
        return upstream.status === 200 ? (await upstream.json()).observations || [] : [];
    } catch (e) {
        return [];
    }
}

// "YYYY-MM-DD HH:MM:SS" in Budva
function budvaTime(ms) {
    return new Intl.DateTimeFormat('sv-SE', {
        timeZone: 'Europe/Podgorica', dateStyle: 'short', timeStyle: 'medium',
    }).format(ms);
}

// Rain between records is the rise of the gauge's daily counter, which restarts at
// midnight. Null when the last hour has too few records to call it dry.
function gaugeRain(rows) {
    const last = rows[rows.length - 1];
    const seen = rows.filter(o => Number.isFinite((o.metric || {}).precipTotal));
    if (seen.filter(o => last.epoch - o.epoch < 3600).length < 9) return null;
    const falls = seen.slice(1).map((o, i) => {
        const before = seen[i], total = o.metric.precipTotal;
        const sameDay = before.obsTimeLocal.slice(0, 10) === o.obsTimeLocal.slice(0, 10);
        return { epoch: o.epoch, hour: o.obsTimeLocal.slice(0, 13),
                 mm: sameDay ? Math.max(0, total - before.metric.precipTotal) : total };
    });
    const sum = keep => Math.round(falls.filter(keep).reduce((s, f) => s + f.mm, 0) * 100) / 100;
    const within = min => sum(f => last.epoch - f.epoch < min * 60);
    return { last_10min: within(10), last_20min: within(20), last_60min: within(60),
             last_180min: within(180), this_hour: sum(f => f.hour === last.obsTimeLocal.slice(0, 13)) };
}

// A sensor that is down reports null, so its field stays null here too.
export function summarizeStation(observations) {
    const rows = (observations || []).filter(o => o.epoch && o.obsTimeLocal)
        .sort((a, b) => a.epoch - b.epoch);
    if (!rows.length) return null;
    const last = rows[rows.length - 1];
    const recent = rows.filter(o => last.epoch - o.epoch < STATION_WINDOW_S);
    const mean = pick => {
        const v = recent.map(pick).filter(Number.isFinite);
        return v.length ? Math.round(v.reduce((s, x) => s + x, 0) / v.length * 100) / 100 : null;
    };
    const metric = name => o => (o.metric || {})[name];
    const kmh = mean(metric('windspeedAvg'));
    return {
        station: 'IBUDVA5',
        epoch: last.epoch,
        local_time: last.obsTimeLocal.replace(' ', 'T'),
        temperature_2m: mean(metric('tempAvg')),
        relative_humidity_2m: mean(o => o.humidityAvg),
        wind_speed_10m: kmh == null ? null : Math.round(kmh / 3.6 * 100) / 100,
        pressure_msl: mean(metric('pressureMax')),
        rain_mm: gaugeRain(rows),
    };
}

function corsHeaders() {
    return {
        'Access-Control-Allow-Origin': '*',
        'Access-Control-Allow-Methods': 'GET, OPTIONS',
        'Access-Control-Expose-Headers': 'Last-Modified, ETag',
    };
}
