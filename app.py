"""Local, single-worker AvatarPointillist demo. Precomputed examples run on CPU."""
import argparse
import base64
import html
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
import traceback

ROOT = Path(__file__).resolve().parent
MEDIA = ('portrait.png', 'animation.mp4', 'rotation.mp4', 'point_cloud.ply',
         'mask.png', 'preview.png', 'gaussian_avatar.ply', 'flame_mesh.obj', 'avatar.zip')
DOWNLOADS = {'avatar.zip': 'Download all', 'gaussian_avatar.ply': 'Gaussian PLY',
             'point_cloud.ply': 'Point PLY', 'flame_mesh.obj': 'FLAME OBJ'}
POINT_HEADER = re.compile(rb'ply\nformat binary_little_endian 1.0\nelement vertex (\d{1,6})\n'
                          rb'property float x\nproperty float y\nproperty float z\nend_header\n')


def cloud(path):
    """Read the XYZ-only PLY from AR. Gradio's PLY reader expects Gaussian splats."""
    if not path or path.stat().st_size > 4_000_000:
        return ''
    raw = path.read_bytes()
    header = POINT_HEADER.match(raw)
    if not header or len(raw) - header.end() != 12 * int(header[1]):
        return ''
    return base64.b64encode(raw[header.end():]).decode('ascii')


def splat_view(path):
    """Adapt a private copy to the Gradio splat viewer's Y-down, +Z camera."""
    if not path:
        return None
    import numpy as np

    head, _, data = path.read_bytes().partition(b'end_header\n')
    fields = 'x y z nx ny nz f_dc_0 f_dc_1 f_dc_2 opacity scale_0 scale_1 scale_2 rot_0 rot_1 rot_2 rot_3'
    count = re.match(rb'ply\nformat binary_little_endian 1.0\nelement vertex (\d{1,6})\n', head)
    if (not data or not count or len(data) != int(count[1]) * 68
            or re.findall(rb'property float (\w+)\n', head) != fields.encode().split()):
        return None
    vertices = np.frombuffer(data, '<f4').reshape(-1, 17).copy()
    # A half turn around X maps (x,y,z) to (x,-y,-z). Left-multiply wxyz quaternions.
    vertices[:, :3] = (vertices[:, :3]+[0., .01, .04])*[4.4, -4.4, -4.4]
    vertices[:, 10:13] += np.log(4.4)
    vertices[:, 13:] = vertices[:, [14, 13, 16, 15]]*[-1, 1, -1, 1]
    display = path.with_name('viewer.ply')
    display.write_bytes(head+b'end_header\n'+vertices.tobytes())
    return display


def examples_in(root):
    """Accept a folder per case, never a client-supplied path or symlink."""
    if not root.is_dir():
        return []
    return [p for p in sorted(root.iterdir()) if p.is_dir() and not p.is_symlink()
            and not p.name.startswith('.') and (p/'portrait.png').is_file()
            and not (p/'portrait.png').is_symlink()]


def example_caption(folder, *, job=None):
    if folder is None:
        return '<div class="ap-state">Ready to generate a new avatar.</div>'
    title = 'Avatar ready' if job else folder.name
    label = job or 'Precomputed example'
    manifest = folder / 'demo.json'
    if not manifest.is_symlink() and manifest.is_file():
        try:
            meta = json.loads(manifest.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            meta = {}
        mode = meta.get('dental_refinement') if isinstance(meta, dict) else None
        if mode == 'manual_fit' and not job:
            label = 'Preset · Fitted teeth'
        elif mode == 'auto':
            label += ' · Teeth refined'
        elif mode == 'skipped':
            label += ' · Teeth refinement skipped'
        elif mode == 'off':
            label += ' · Teeth refinement off'
    return f'<div class="ap-state"><b>{html.escape(title)}</b><span>{html.escape(label)}</span></div>'


def stage(folder, cache):
    """Expose only finished public outputs. Keep logs and intermediate arrays private."""
    if folder.is_symlink() or not folder.is_dir():
        raise ValueError('Expected a completed demo directory')
    public = Path(tempfile.mkdtemp(prefix='media-', dir=cache))
    result = {}
    for name in MEDIA:
        source = folder/name
        if not source.is_symlink() and source.is_file() and source.stat().st_size:
            result[name] = shutil.copyfile(source, public/name)
    result['viewer.ply'] = splat_view(result.get('gaussian_avatar.ply'))
    return result


class LocalAssets:
    """Keep browser assets local, including on installations with optional CDN scripts."""
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        async def local(message):
            if message['type'] == 'http.response.start':
                message['headers'].append((
                    b'content-security-policy',
                    b"default-src 'self' blob: data:; script-src 'self' 'unsafe-inline' 'unsafe-eval' blob:; "
                    b"style-src 'self' 'unsafe-inline'; frame-ancestors 'self'"))
            await send(message)

        await self.app(scope, receive, local)


def can_generate():
    try:
        import torch
        return torch.cuda.device_count() == 1
    except (ImportError, RuntimeError, OSError):
        return False


def configure_media():
    # Gradio tests for ffmpeg but then invokes ffprobe. A standalone ffmpeg
    # binary is common in ML environments. All our videos are already H.264.
    if shutil.which('ffmpeg') and not shutil.which('ffprobe'):
        from gradio import processing_utils
        processing_utils.ffmpeg_installed = lambda: False


def build_app(options, cache):
    import gradio as gr

    preview = options.preview_only or not can_generate()
    samples = examples_in(options.examples)
    if preview and not samples:
        raise SystemExit('Preview needs at least one example. Point --examples to a folder of demo outputs.')
    staged = [stage(folder, cache) for folder in samples]
    initial = staged[0] if staged else {}
    script = (ROOT/'scripts/demo_points.js').read_text()
    mode = 'Preview' if preview else 'H100 · Fast AR' if options.fast else 'Single GPU'

    captions = [example_caption(folder) for folder in samples]

    def outputs(media, note):
        return [
            media.get('animation.mp4'), media.get('rotation.mp4'), cloud(media.get('point_cloud.ply')),
            media.get('mask.png'), media.get('preview.png'), note,
            media.get('viewer.ply'), gr.update(visible=bool(media.get('viewer.ply'))),
            *(gr.update(value=media.get(k), visible=k in media) for k in DOWNLOADS),
        ]

    def load_example(evt: gr.SelectData):
        i = evt.index
        if type(i) is not int or not 0 <= i < len(staged):
            raise gr.Error('Choose an example in the gallery.')
        return [staged[i]['portrait.png'], None, *outputs(staged[i], captions[i])]

    def generate(image, mask, refine_teeth=True, progress=gr.Progress()):
        if preview:
            raise gr.Error('Generation requires a configured GPU environment.')
        if not image:
            raise gr.Error('Upload a PNG or JPEG portrait.')
        from demo import run_demo

        options.output_root.mkdir(parents=True, exist_ok=True)
        private = Path(tempfile.mkdtemp(dir=options.output_root, prefix='job-'))
        try:
            run_demo(Path(image), private/'avatar', mask=Path(mask) if mask else None,
                     fast=options.fast, frames=options.frames, progress=progress,
                     refine_teeth=refine_teeth)
            result = stage(private/'avatar', cache)
        except Exception as exc:
            traceback.print_exc()
            raise gr.Error(f'Generation failed for {private.name}. See the local terminal for details.') from exc
        return outputs(result, example_caption(private/'avatar', job=private.name))

    with gr.Blocks(title='AvatarPointillist', analytics_enabled=False) as app:
        gr.HTML(f"""<header class="ap-head">
            <div><h1>AvatarPointillist</h1><p>Autoregressive 4D Gaussian avatarization</p></div>
            <span>{mode}</span></header>""")
        with gr.Row(elem_id='ap-work'):
            with gr.Column(scale=4, min_width=290, elem_id='ap-source'):
                gr.HTML('<h2 class="ap-label">Source portrait</h2>')
                portrait = gr.Image(initial.get('portrait.png'), type='filepath', image_mode=None,
                                    format='png', sources=['upload'], interactive=not preview,
                                    height=328, show_label=False, container=False, buttons=[],
                                    placeholder='Drop a PNG or JPEG here', elem_id='ap-portrait')
                mask = gr.Image(type='filepath', image_mode=None, format='png', sources=['upload'],
                                label='Mask', height=144, visible=False) if preview else None
                if not preview:
                    with gr.Accordion('Foreground mask · optional', open=False):
                        mask = gr.Image(type='filepath', image_mode=None, format='png', sources=['upload'],
                                        show_label=False, height=128, buttons=[])
                        gr.Markdown('Use a grayscale PNG, or leave empty for automatic matting or PNG alpha.')
                    teeth = gr.Checkbox(label='Refine teeth', value=getattr(options, 'refine_teeth', True),
                                        elem_id='ap-teeth')
                    submit = gr.Button('Generate avatar', variant='primary', elem_id='ap-submit')
                if samples:
                    gr.HTML('<h2 class="ap-label">Examples</h2>')
                    gallery = gr.Gallery([m['portrait.png'] for m in staged], show_label=False,
                                         columns=min(max(len(samples), 3), 4), rows=1, height=96,
                                         object_fit='contain', allow_preview=False, interactive=False,
                                         selected_index=0, buttons=[], elem_id='ap-samples')
            with gr.Column(scale=7, min_width=340, elem_id='ap-view'):
                with gr.Tabs(elem_id='ap-tabs'):
                    video_args = dict(interactive=False, height=442, show_label=False, container=False,
                                      buttons=['download', 'fullscreen'], autoplay=True, loop=True)
                    with gr.Tab('Motion'):
                        motion = gr.Video(initial.get('animation.mp4'), elem_id='ap-motion', **video_args)
                    with gr.Tab('Turntable'):
                        orbit = gr.Video(initial.get('rotation.mp4'), elem_id='ap-orbit', **video_args)
                    with gr.Tab('Point cloud'):
                        points = gr.HTML(cloud(initial.get('point_cloud.ply')), html_template='<div></div>',
                                         js_on_load=script, elem_id='ap-cloud')
                    with gr.Tab('3DGS', visible=bool(initial.get('viewer.ply'))) as gs_tab:
                        gaussian = gr.Model3D(initial.get('viewer.ply'), height=402, interactive=False,
                                              buttons=[], show_label=False, elem_id='ap-gs')
                        gr.HTML('<div class="ap-point-note">Drag to rotate · Scroll to zoom · WebGL 2</div>')
                    with gr.Tab('Mask'):
                        alpha = gr.Image(initial.get('mask.png'), interactive=False, height=442,
                                         show_label=False, container=False, elem_id='ap-alpha')
                    with gr.Tab('Still'):
                        still = gr.Image(initial.get('preview.png'), interactive=False, height=442,
                                         show_label=False, container=False, elem_id='ap-still')
                status = gr.HTML(captions[0] if captions else example_caption(None), elem_id='ap-status')
                with gr.Row(elem_id='ap-downloads'):
                    files = [gr.DownloadButton(label, value=initial.get(key), visible=key in initial,
                                               min_width=110, variant='primary' if key == 'avatar.zip' else 'secondary')
                             for key, label in DOWNLOADS.items()]
        results = [motion, orbit, points, alpha, still, status, gaussian, gs_tab, *files]
        if samples:
            gallery.select(load_example, None, [portrait, mask, *results], queue=False,
                           api_visibility='private', show_progress='hidden')
        if not preview:
            gr.on([portrait.upload, portrait.clear], lambda: [None, *outputs({}, example_caption(None))],
                  None, [mask, *results], queue=False, api_visibility='private', show_progress='hidden')
            submit.click(generate, [portrait, mask, teeth], results, api_name='generate',
                         concurrency_limit=1, concurrency_id='inference', show_progress_on=[status])
        gr.HTML('<footer class="ap-foot">Local preview · Select a portrait to compare precomputed results.</footer>'
                if preview else '<footer class="ap-foot">Processed locally · One generation at a time.</footer>')

    return app.queue(default_concurrency_limit=1, api_open=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--examples', type=Path, default=ROOT/'examples')
    parser.add_argument('--output-root', type=Path, default=ROOT/'outputs/gradio')
    parser.add_argument('--fast', action='store_true', help='Use the H100 fast AR path')
    parser.add_argument('--no-teeth', dest='refine_teeth', action='store_false',
                        help='Start with Refine teeth unchecked for new avatars')
    parser.add_argument('--frames', type=int, default=0, help='Limit motion frames, zero for all')
    parser.add_argument('--port', type=int, default=7860)
    parser.add_argument('--preview-only', action='store_true', help='Browse examples without a GPU')
    args = parser.parse_args()
    if not 1 <= args.port <= 65535 or args.frames < 0:
        parser.error('Specify a valid port and a nonnegative frame limit.')
    os.environ['GRADIO_ANALYTICS_ENABLED'] = 'False'
    # The Gradio server checks its own local startup URL before accepting clients.
    bypass = os.environ.get('no_proxy') or os.environ.get('NO_PROXY') or ''
    os.environ['no_proxy'] = os.environ['NO_PROXY'] = ','.join(filter(None, [bypass, 'localhost', '127.0.0.1']))
    with tempfile.TemporaryDirectory(prefix='avatarpointillist-') as tmp:
        os.environ['GRADIO_TEMP_DIR'] = str(Path(tmp)/'uploads')
        import gradio as gr
        from starlette.middleware import Middleware

        configure_media()
        theme = gr.themes.Base(primary_hue='teal', neutral_hue='slate', font=['system-ui', 'sans-serif'],
                               font_mono=['ui-monospace', 'monospace'])
        # Keep the gallery's white backgrounds and labels readable in either OS theme.
        theme.set(**{name: getattr(theme, name[:-5]) for name in vars(theme)
                     if name.endswith('_dark') and hasattr(theme, name[:-5])})
        app = build_app(args, Path(tmp))
        app.launch(share=False, server_name='127.0.0.1', server_port=args.port,
                   app_kwargs=dict(middleware=[Middleware(LocalAssets)]),
                   max_file_size='32mb', enable_monitoring=False, footer_links=[],
                   theme=theme, css=(ROOT/'scripts/demo_ui.css').read_text())


if __name__ == '__main__':
    main()
