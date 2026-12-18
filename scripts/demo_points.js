// Coordinates are AP world-space XYZ. No WebGL or network access needed.
function mount() {
    const encoded = props.value;
    if (!encoded) {
        element.textContent = 'No point cloud available.';
        return;
    }
    const raw = Uint8Array.from(atob(encoded), c => c.charCodeAt(0));
    const xyz = new Float32Array(raw.buffer);
    const count = xyz.length / 3;
    element.innerHTML = '<canvas tabindex="0" aria-label="AR point cloud. Drag to rotate. Scroll to zoom. Double-click to reset."></canvas>' +
        '<div class="ap-point-note"><span></span><button>Reset view</button></div>';
    const canvas = element.querySelector('canvas');
    element.querySelector('span').textContent = count.toLocaleString() + ' points · Drag to rotate · Scroll to zoom';
    const ctx = canvas.getContext('2d', {alpha: false});
    const mins = [Infinity,Infinity,Infinity], maxs = [-Infinity,-Infinity,-Infinity];
    for (let i = 0; i < xyz.length; i++) {
        mins[i%3] = Math.min(mins[i%3], xyz[i]);
        maxs[i%3] = Math.max(maxs[i%3], xyz[i]);
    }
    const center = mins.map((v,i) => (v+maxs[i])/2);
    const extent = Math.max(...mins.map((v,i) => maxs[i]-v));
    let yaw = 0, pitch = 0, zoom = 1, start, frame;
    const palette = Array.from({length:64}, (_,i) => {
        const t = i/63;
        return 'rgb('+Math.floor(35+197*t)+','+Math.floor(100+143*t)+','+Math.floor(150+48*t)+')';
    });
    const buckets = palette.map(() => []);
    function draw(){
        const dpr = Math.min(devicePixelRatio || 1, 2);
        const w = canvas.width = Math.round(canvas.clientWidth*dpr);
        const h = canvas.height = Math.round(canvas.clientHeight*dpr);
        if (!w || !h) return;
        const scale = .88*Math.min(w,h)*zoom/extent;
        const c = Math.cos(yaw), s = Math.sin(yaw), p = Math.cos(pitch), q = Math.sin(pitch);
        ctx.fillStyle = '#102730';
        ctx.fillRect(0,0,w,h);
        for (const b of buckets) b.length = 0;
        for (let i=0; i<xyz.length; i+=3) {
            const x=xyz[i]-center[0], y=xyz[i+1]-center[1], z=xyz[i+2]-center[2];
            const depth = c*z-s*x;
            const t = Math.round(32+68*(depth*p+y*q)/extent);
            buckets[Math.min(63,Math.max(0,t))].push(w/2+scale*(x*c+z*s), h/2-scale*(p*y-q*depth));
        }
        const r = 1.55*dpr*Math.sqrt(zoom);
        buckets.forEach((b,i) => {
            ctx.fillStyle = palette[i];
            for(let j=0;j<b.length;j+=2) ctx.fillRect(b[j],b[j+1],r,r);
        });
    }
    function paint(){ cancelAnimationFrame(frame); frame=requestAnimationFrame(draw); }
    function reset(){ yaw=pitch=0; zoom=1; paint(); }
    canvas.onpointerdown = e => {
        canvas.setPointerCapture(e.pointerId);
        start = [e.clientX,e.clientY,yaw,pitch];
    };
    canvas.onpointermove = e => {
        if (!start || !canvas.hasPointerCapture(e.pointerId)) return;
        yaw = start[2]+(e.clientX-start[0])*.009;
        pitch = Math.max(-Math.PI/2,Math.min(Math.PI/2,start[3]+(e.clientY-start[1])*.009));
        paint();
    };
    canvas.onwheel = e => {
        e.preventDefault();
        zoom = Math.max(.5, Math.min(4,zoom*Math.exp(-e.deltaY*.0015)));
        paint();
    };
    canvas.ondblclick = element.querySelector('button').onclick = reset;
    const observer = new ResizeObserver(paint);
    observer.observe(canvas);
    paint();
}
if (typeof watch === 'function') watch('value', mount);
else {
    const observer = new MutationObserver(() => {
        if (!element.querySelector('canvas') && props.value) mount();
    });
    observer.observe(element, {childList: true});
}
mount();
