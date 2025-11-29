from flask import Flask, render_template_string, jsonify
import time as pytime
import threading
import logging

log = logging.getLogger('werkzeug')
log.setLevel(logging.ERROR)

HTML = '''
<!DOCTYPE html>
<html>
<head>
<meta charset="UTF-8">
<title>JOI</title>
<style>
* { margin: 0; padding: 0; box-sizing: border-box; }
body { 
    background: #0a0a0f; 
    min-height: 100vh; 
    display: flex; 
    align-items: center; 
    justify-content: center;
    font-family: 'SF Pro', -apple-system, sans-serif;
}
canvas { display: block; }
#state-label {
    position: fixed;
    bottom: 30px;
    left: 50%;
    transform: translateX(-50%);
    color: rgba(255,255,255,0.3);
    font-size: 12px;
    letter-spacing: 3px;
    text-transform: uppercase;
}
</style>
</head>
<body>
<canvas id="c"></canvas>
<div id="state-label">SLEEP</div>
<script>
const canvas = document.getElementById('c');
const ctx = canvas.getContext('2d');
const label = document.getElementById('state-label');

const NUM_ELEMENTS = 24;
const COLOR = '#00d4ff';
const DOT_RADIUS = 4;

let W, H, CX, CY;
let state = -1;
let targetVolume = 0;
let currentVolume = 0;
let prevState = -1;
let dots = [];
let time = 0;
let orbitAngle = 0;
let wavePhases = [];
for (let i = 0; i < NUM_ELEMENTS; i++) wavePhases.push(Math.random() * Math.PI * 2);

function resize() {
    W = canvas.width = window.innerWidth;
    H = canvas.height = window.innerHeight;
    CX = W / 2;
    CY = H / 2;
}
window.addEventListener('resize', resize);
resize();

for (let i = 0; i < NUM_ELEMENTS; i++) {
    dots.push({ x: 0, y: 0 });
}

const LABELS = { '-1': 'SLEEP', '0': 'LISTENING', '1': 'PROCESSING', '2': 'PLAYING' };
const HEARTBEAT_TIMEOUT = 2000;
let lastUpdateTime = Date.now();

function getSleepPositions(radius) {
    const breath = Math.sin(time * 0.8) * 0.06;
    const r = radius * (1 + breath);
    const pos = [];
    for (let i = 0; i < NUM_ELEMENTS; i++) {
        const angle = (i / NUM_ELEMENTS) * Math.PI * 2;
        const sin = Math.sin(angle);
        const cos = Math.cos(angle);
        const squash = sin > 0 ? 0.5 + 0.3 * (1 - sin) : 1.0;
        const yOffset = sin > 0 ? r * 0.25 : 0;
        const breathY = sin < 0 ? breath * radius * 0.3 : 0;
        pos.push({ 
            x: CX + cos * r, 
            y: CY + sin * r * squash + yOffset - breathY
        });
    }
    return pos;
}

function getCirclePositions(radius, offset = 0) {
    const pos = [];
    for (let i = 0; i < NUM_ELEMENTS; i++) {
        const angle = (i / NUM_ELEMENTS) * Math.PI * 2 + offset;
        pos.push({ x: CX + Math.cos(angle) * radius, y: CY + Math.sin(angle) * radius });
    }
    return pos;
}

function getLinePositions(vol) {
    const pos = [];
    const lineWidth = Math.min(W * 0.6, 400);
    const startX = CX - lineWidth / 2;
    const amp = vol * 60;
    for (let i = 0; i < NUM_ELEMENTS; i++) {
        const t = i / (NUM_ELEMENTS - 1);
        const x = startX + t * lineWidth;
        const wave = amp * Math.sin(t * Math.PI * 3 + time * 6 + wavePhases[i]);
        pos.push({ x, y: CY + wave });
    }
    return pos;
}

function update() {
    time += 0.016;
    if (state === 1) orbitAngle += 0.03;
    
    const volLerp = 0.18;
    currentVolume += (targetVolume - currentVolume) * volLerp;
    
    let targets;
    const baseRadius = Math.min(W, H) * 0.15;
    
    if (state === -1) {
        targets = getSleepPositions(baseRadius);
    } else if (state === 0) {
        targets = getLinePositions(currentVolume);
    } else if (state === 1) {
        targets = getCirclePositions(baseRadius, orbitAngle);
    } else if (state === 2) {
        const pulseRadius = baseRadius * (0.6 + currentVolume * 0.8);
        targets = getCirclePositions(pulseRadius, 0);
    }
    
    const posLerp = state === prevState ? 0.2 : 0.1;
    if (state !== prevState) {
        if (state !== 1) orbitAngle = 0;
        prevState = state;
    }
    
    for (let i = 0; i < NUM_ELEMENTS; i++) {
        dots[i].x += (targets[i].x - dots[i].x) * posLerp;
        dots[i].y += (targets[i].y - dots[i].y) * posLerp;
    }
}

function draw() {
    ctx.fillStyle = '#0a0a0f';
    ctx.fillRect(0, 0, W, H);
    
    ctx.shadowColor = COLOR;
    ctx.shadowBlur = 15;
    ctx.fillStyle = COLOR;
    
    for (const dot of dots) {
        ctx.beginPath();
        ctx.arc(dot.x, dot.y, DOT_RADIUS, 0, Math.PI * 2);
        ctx.fill();
    }
    
    ctx.shadowBlur = 0;
    label.textContent = LABELS[state] || 'UNKNOWN';
}

function loop() {
    update();
    draw();
    requestAnimationFrame(loop);
}

let lastServerTs = 0;
async function poll() {
    try {
        const res = await fetch('/state');
        const data = await res.json();
        if (data.ts !== lastServerTs) {
            lastServerTs = data.ts;
            lastUpdateTime = Date.now();
            state = data.code;
            targetVolume = data.volume;
        } else if (Date.now() - lastUpdateTime > HEARTBEAT_TIMEOUT) {
            state = -1;
            targetVolume = 0;
        }
    } catch (e) {
        if (Date.now() - lastUpdateTime > HEARTBEAT_TIMEOUT) {
            state = -1;
            targetVolume = 0;
        }
    }
    setTimeout(poll, 30);
}

for (let i = 0; i < NUM_ELEMENTS; i++) {
    const angle = (i / NUM_ELEMENTS) * Math.PI * 2;
    const r = Math.min(W, H) * 0.15;
    dots[i].x = CX + Math.cos(angle) * r;
    dots[i].y = CY + Math.sin(angle) * r;
}

loop();
poll();
</script>
</body>
</html>
'''

_state_getter = None

def create_app(state_getter):
    global _state_getter
    _state_getter = state_getter
    app = Flask(__name__)
    
    @app.route('/')
    def index():
        return render_template_string(HTML)
    
    @app.route('/state')
    def get_state():
        if _state_getter:
            return jsonify(_state_getter())
        return jsonify({"code": -1, "volume": 0.0, "ts": pytime.time()})
    
    return app


def run_webui(state_getter, host='127.0.0.1', port=5001):
    app = create_app(state_getter)
    app.run(host=host, port=port, debug=False, threaded=True, use_reloader=False)


def start_webui_thread(state_getter, host='127.0.0.1', port=5001):
    t = threading.Thread(target=run_webui, args=(state_getter, host, port), daemon=True)
    t.start()
    return t


if __name__ == '__main__':
    default_state = {"code": -1, "volume": 0.0, "ts": pytime.time()}
    run_webui(lambda: default_state)
